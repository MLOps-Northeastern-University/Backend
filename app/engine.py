"""The inference engine's client: the only way the Backend scores with the released model.

The engine (MLModel Model_Pipeline/serving/, the Cloud Run service `engine`) loads the version the
registry's active.json names and scores a patient's hours from the copy of their watch chunks
(app/chunk_copies.py). Only the Backend's accounts may call it (run.invoker, infra/engine.tf), so
each call carries a Google ID token for this service's own account, made for the engine's address.

    engine = EngineClient(settings.engine_url)
    engine.model()                                     # {"model_id", "version", "candidate", ...}
    engine.score(patient_id, "right", [hour, ...])     # {"model_id", ..., "hours": [{...}, ...]}

ENGINE_URL names it. An http://localhost address (the engine on a laptop) is called without a token.
A call that can't get through (the engine starting, a cold start, a network blip) is tried again
a few times; one the engine refuses (the patient's record lacks what the model needs) is not.
"""
import logging
import threading
import time
from datetime import datetime
from functools import lru_cache

import httpx

logger = logging.getLogger("mednova.scoring")

# The engine's own limit on hours per call (serving/scoring.py MAX_HOURS).
MAX_HOURS = 72
# The engine's request timeout is 120 s (infra/engine.tf); a call waits a little longer.
TIMEOUT_S = 130
# Statuses worth trying again: not loaded yet, overloaded, or a gateway in between.
RETRY_STATUS = {429, 500, 502, 503, 504}
# Google ID tokens last an hour; one is made again after this.
TOKEN_LIFE_S = 50 * 60


class EngineError(RuntimeError):
    """The engine couldn't be reached, or answered with an error, after the retries."""


class EngineRefused(EngineError):
    """The engine refused the request as asked (422): e.g. the patient's affected side isn't set."""


class EngineClient:
    def __init__(self, url: str, retries: int = 3, backoff_s: float = 1.0, http: httpx.Client | None = None,
                 token_source=None):
        self.url = url.rstrip("/")
        self.retries = retries
        self.backoff_s = backoff_s
        self.http = http or httpx.Client(timeout=TIMEOUT_S)
        local = self.url.startswith(("http://localhost", "http://127.0.0.1"))
        self._token_source = token_source or (None if local else _google_id_token)
        self._token: tuple[str, float] | None = None
        self._lock = threading.Lock()

    # ---- calls ---------------------------------------------------------------------------------

    def model(self) -> dict:
        """What the engine serves: {"model_id", "version", "candidate", "needs", ...}."""
        return self._call("GET", "/v1/model")

    def status(self, timeout_s: float = 5.0) -> dict:
        """/v1/model once, with no retries, for the admin area: what it serves, or why it serves
        nothing. A 503 (no model ready) has the same fields as a 200, with "ready": false."""
        try:
            response = self.http.get(self.url + "/v1/model", headers=self._headers(), timeout=timeout_s)
        except httpx.HTTPError as exc:
            raise EngineError(f"the engine didn't answer: {type(exc).__name__}: {exc}") from None
        if response.status_code in (200, 503):
            try:
                return response.json()
            except ValueError:
                pass
        raise EngineError(f"the engine answered {response.status_code}: {_detail(response)}")

    def score(self, patient_id, affected_side: str | None, hours: list[datetime], context: dict | None = None) -> dict:
        """Score up to MAX_HOURS hours of the patient's (UTC hour starts; the current one may be among them).

        context: for a model that reads them (GET /v1/model's needs has "events"), {"dbs": bool | None,
        "doses": [{"taken_at", "name", "dose"}], "check_ins": [{"answered_at", "kinesia", "tremor"}]}
        (scoring/engine_scores.score_context). Left out otherwise, so an engine from before them still
        takes the request.
        """
        if len(hours) > MAX_HOURS:
            raise ValueError(f"{len(hours)} hours in one call; the engine takes at most {MAX_HOURS}")
        body = {"patient": {"id": str(patient_id), "affected_side": affected_side},
                "hours": [h.isoformat() for h in hours]}
        if context is not None:
            body["patient"]["dbs"] = context.get("dbs")
            body["doses"] = context.get("doses", [])
            body["check_ins"] = context.get("check_ins", [])
        return self._call("POST", "/v1/score", body)

    # ---- plumbing ------------------------------------------------------------------------------

    def _headers(self) -> dict:
        if self._token_source is None:
            return {}
        with self._lock:
            if self._token is None or time.monotonic() - self._token[1] > TOKEN_LIFE_S:
                self._token = (self._token_source(self.url), time.monotonic())
            return {"Authorization": f"Bearer {self._token[0]}"}

    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        last = None
        for attempt in range(self.retries + 1):
            if attempt:
                time.sleep(self.backoff_s * 2 ** (attempt - 1))
            try:
                response = self.http.request(method, self.url + path, json=body, headers=self._headers())
            except httpx.HTTPError as exc:
                last = f"{type(exc).__name__}: {exc}"
                continue
            if response.status_code == 200:
                return response.json()
            detail = _detail(response)
            if response.status_code == 422:
                raise EngineRefused(detail)
            last = f"{response.status_code}: {detail}"
            if response.status_code == 401 or response.status_code == 403:
                with self._lock:
                    self._token = None                    # a fresh token on the next try
            elif response.status_code not in RETRY_STATUS:
                break
        logger.warning("engine %s %s failed: %s", method, path, last)
        raise EngineError(f"the engine didn't answer {method} {path}: {last}")


def _detail(response: httpx.Response) -> str:
    try:
        return str(response.json().get("detail", response.text))[:300]
    except ValueError:
        return response.text[:300]


def _google_id_token(audience: str) -> str:
    """An ID token for this machine's Google account (on Cloud Run, the service's), for audience."""
    import google.auth.transport.requests
    import google.oauth2.id_token

    return google.oauth2.id_token.fetch_id_token(google.auth.transport.requests.Request(), audience)


@lru_cache
def _client(url: str) -> EngineClient:
    # One retry: a scoring task's call has to end within its deadline (app/cloud_tasks.py), and Cloud
    # Tasks tries a failed task again itself.
    return EngineClient(url, retries=1)


def engine_client() -> EngineClient | None:
    """The API's one client for ENGINE_URL (it keeps its token and connections), or None when unset."""
    from app.config import settings

    return _client(settings.engine_url) if settings.engine_url else None
