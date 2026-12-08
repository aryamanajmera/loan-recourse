"""The script that times the API where it is deployed.

No test here needs the internet. Local runs the real service as a local process, so the whole
measurement runs against real answers, a real rate limit and a service that goes away and
comes back. What only a service on the internet does, such as a proxy answering in its place,
is played by stand-ins with answers given in advance."""
import asyncio
import datetime
import http.client
import io
import json
import os
import socket
import ssl
import subprocess
import sys
import time
import types
import urllib.error

import numpy as np
import pytest
from starlette.responses import PlainTextResponse

from api.guards import RateLimit
from api.service import LIMITED, Settings
from src import api_benchmark as bench
from src import api_live as live
from src.api_benchmark import APPROVED, NONE, SUGGESTIONS
from src.config import MODEL_NAMES, ROOT
from test_api_benchmark import CHECKED_AFTER, CHECKED_BEFORE, COMPARED, TIMINGS, cells, changed

LABELS = list(MODEL_NAMES.values())
PLAIN = "gradient_boosting"
PEOPLE = bench.applicants()[:3]  # declined with suggestions, approved and declined with none under plain XGBoost
BODY = dict(model=PLAIN, **PEOPLE[0])
BASE = "https://example.onrender.com"
UP = (200, b'{"status":"ok"}', 0.25, None)


@pytest.fixture(autouse=True)
def straight_to_this_machine(monkeypatch):
    """The tests talk to this machine, so never through a proxy this machine may have."""
    monkeypatch.setattr(live, "OPEN", bench.DIRECT)


class Local:
    """The real service as a local process on a free port, with the given settings."""

    def __init__(self, **settings):
        self.settings = {name: str(value) for name, value in settings.items()}
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            self.base = f"http://127.0.0.1:{free.getsockname()[1]}"
        self.process = None
        self.start()
        self.wait()

    def start(self) -> None:
        self.process = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", self.base.rsplit(":", 1)[1]],
                                        cwd=ROOT, env={**os.environ, **self.settings},
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def wait(self) -> None:
        for _ in range(600):
            try:
                if bench.ask(self.base, "/health", timeout=2)[0] == 200:
                    return
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("the local service did not start")

    def stop(self) -> None:
        self.process.terminate()
        self.process.wait(30)


@pytest.fixture(scope="module")
def service():
    local = Local(SEARCH_STEPS=5, RATE_LIMIT=100_000)
    yield local
    local.stop()


@pytest.fixture
def strict():
    """A service that lets through 5 requests a second."""
    local = Local(SEARCH_STEPS=5, RATE_LIMIT=5, RATE_WINDOW=1)
    yield local
    local.stop()


class Script:
    """Stands in for ask() with answers given in advance. An exception among them is raised.
    When they run out, `then` is the answer every time, up to 500 times: code that never stops
    asking fails its test and does not hang it."""

    def __init__(self, *answers, then=None):
        self.answers, self.then, self.asked, self.headers = list(answers), then, [], []

    def __call__(self, base, path, body=None, timeout=None, headers=None):
        self.asked.append((base, path, body))
        self.headers.append(headers)
        assert len(self.asked) <= 500, "asked far too often"
        answer = self.answers.pop(0) if self.answers else self.then
        if isinstance(answer, BaseException):
            raise answer
        return answer


def gave(status: int, raw: bytes = b"", wait: float | None = None) -> tuple:
    return status, raw, 0.5, wait


A_SCORE = b'{"model":"logistic_regression","decision":"declined","estimated_default_risk":0.31,"approval_cutoff":0.21}'
A_REFUSAL = b'{"errors":[{"field":null,"message":"Too many requests. Try again in 58 seconds."}]}'
SCORE = gave(200, A_SCORE)
REFUSAL = gave(429, A_REFUSAL, wait=58.0)  # the service's own: it says how long to wait and carries its list of errors
SCORED, REFUSED, TURNED_AWAY, UNCLEAR = live.SCORED, live.REFUSED, live.TURNED_AWAY, live.UNCLEAR
CF, XFF = live.CLAIMS

# uvicorn believes an X-Forwarded-For header that comes from the machine it runs on, as it would
# from a proxy running beside it. The tests ask from that machine, so a service that is to
# believe no header about who is calling is told to believe that one from some other address only.
NOBODY = {"FORWARDED_ALLOW_IPS": "192.0.2.1"}


class Clock:
    """A clock that only moves when it is told to, or slept on."""

    def __init__(self):
        self.now, self.slept = 0.0, []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def caller(limit: int = 1000, window: float = 60.0) -> tuple:
    clock = Clock()
    return live.Caller(limit, window, clock=clock, sleep=clock.sleep), clock


def no_sleep(seconds: float) -> None:
    pass


# ---------------------------------------------------------------------------
# One request
# ---------------------------------------------------------------------------

def test_the_script_assumes_the_services_own_settings():
    assert (live.LIMIT, live.WINDOW) == (Settings.rate_limit, Settings.rate_window)
    assert set(live.LIMITED) == LIMITED
    assert live.IDLE_MINUTES > 15  # Render puts a free service to sleep after 15 minutes


def test_ask_returns_the_status_the_body_the_time_and_how_long_to_wait(service, strict):
    status, raw, seconds, wait = live.ask(service.base, "/health")
    assert (status, json.loads(raw), wait) == (200, {"status": "ok"}, None) and 0 < seconds < 30
    status, raw, _, wait = live.ask(service.base, "/score", dict(BODY, age=17))
    assert (status, wait) == (422, None) and json.loads(raw)["errors"][0]["field"] == "age"
    assert live.ask(service.base, "/nowhere")[0] == 404
    assert live.ask(service.base, "/score", BODY)[:2] == bench.ask(service.base, "/score", BODY)[:2]

    answers = [live.ask(strict.base, "/score", BODY) for _ in range(6)]
    assert [answer[0] for answer in answers] == [200] * 5 + [429]
    assert [answer[3] for answer in answers] == [None] * 5 + [1.0]  # the service's Retry-After, in seconds


class Opener:
    """Stands in for the opener: remembers the request and answers with a status and headers."""

    def __init__(self, status: int = 200, body: bytes = b"{}", **headers):
        self.status, self.body, self.headers = status, body, http.client.HTTPMessage()
        for name, value in headers.items():
            self.headers[name.replace("_", "-")] = value

    def open(self, request, timeout=None):
        self.request, self.timeout = request, timeout
        if self.status >= 400:
            raise urllib.error.HTTPError(request.full_url, self.status, "refused", self.headers, io.BytesIO(self.body))
        return self

    def __enter__(self):
        return self

    def __exit__(self, *reason):
        return False

    def read(self) -> bytes:
        return self.body


def test_ask_sends_json_under_a_name_of_its_own(monkeypatch):
    opener = Opener()
    monkeypatch.setattr(live, "OPEN", opener)
    assert live.ask(BASE, "/score", BODY, timeout=12)[:2] == (200, b"{}")
    sent = opener.request
    assert (sent.full_url, sent.get_method(), opener.timeout) == (BASE + "/score", "POST", 12)
    assert json.loads(sent.data) == BODY
    # a name of its own: some proxies turn away the name Python's own client gives
    assert sent.get_header("User-agent") == "loan-recourse-api-live" and sent.get_header("Content-type") == "application/json"
    live.ask(BASE, "/health")
    assert (opener.request.get_method(), opener.request.data, opener.timeout) == ("GET", None, bench.REQUEST_TIMEOUT)
    assert opener.request.header_items() == [("Content-type", "application/json"), ("User-agent", "loan-recourse-api-live")]
    live.ask(BASE, "/score", BODY, headers={"CF-Connecting-IP": "203.0.113.7"})  # more headers go on top of the usual ones
    assert opener.request.header_items() == [("Content-type", "application/json"), ("User-agent", "loan-recourse-api-live"),
                                             ("Cf-connecting-ip", "203.0.113.7")]


@pytest.mark.parametrize("header, seconds", [("12", 12.0), ("0", 0.0), ("Wed, 21 Oct 2026 07:28:00 GMT", None), ("", None)])
def test_only_a_retry_after_in_seconds_is_passed_on(monkeypatch, header, seconds):
    monkeypatch.setattr(live, "OPEN", Opener(429, b"slow down", Retry_After=header))
    assert live.ask(BASE, "/score", BODY)[::3] == (429, seconds) and live.ask(BASE, "/score", BODY)[1] == b"slow down"
    monkeypatch.setattr(live, "OPEN", Opener(200, Retry_After=header))  # a proxy can put one on any answer
    assert live.ask(BASE, "/score", BODY)[::3] == (200, seconds)


def test_only_the_services_own_answer_counts_as_up():
    assert live.is_up(200, b'{"status":"ok"}') and live.is_up(200, b'{"status": "ok"}\n')
    assert not live.is_up(200, b"<html>Your service is waking up</html>")
    assert not live.is_up(200, b'{"status":"starting"}') and not live.is_up(200, b"[]") and not live.is_up(200, b"")
    assert not live.is_up(503, b'{"status":"ok"}')


# ---------------------------------------------------------------------------
# Waking the service
# ---------------------------------------------------------------------------

def test_wake_asks_health_until_the_service_itself_answers(monkeypatch, service):
    asked = Script(ConnectionRefusedError("nobody is listening"), gave(502), gave(200, b"<html>waking up</html>"),
                   http.client.RemoteDisconnected("gone"), gave(503), UP)
    monkeypatch.setattr(live, "ask", asked)
    slept = []
    woke = live.wake(BASE, slept.append)
    assert woke["seen"] == ["no connection", "502", "a page in place of the answer", "no connection", "503"]
    assert woke["seconds"] >= 0 and slept == [1] * 5 and asked.asked == [(BASE, "/health", None)] * 6
    monkeypatch.undo()

    monkeypatch.setattr(live, "OPEN", bench.DIRECT)
    woke = live.wake(service.base)  # a service that is up answers the first request
    assert woke["seen"] == [] and 0 < woke["seconds"] < 5


def test_wake_times_from_the_first_request_to_the_services_answer(monkeypatch):
    def slow(base, path, body=None, timeout=None):
        time.sleep(0.2)
        return answers.pop(0)
    answers = [gave(502), UP]
    monkeypatch.setattr(live, "ask", slow)
    assert 0.4 <= live.wake(BASE, no_sleep)["seconds"] < 2  # the try that failed is part of the wait


def test_wake_gives_one_try_as_long_as_the_whole_wait(monkeypatch):
    """Render can hold the request that wakes a service until the service is up."""
    timeouts = []
    monkeypatch.setattr(live, "ask", lambda base, path, body=None, timeout=None: timeouts.append(timeout) or UP)
    live.wake(BASE)
    assert timeouts == [live.WAKE_TIMEOUT] and live.WAKE_TIMEOUT >= 120


def test_a_service_that_never_wakes_is_given_up_on(monkeypatch):
    monkeypatch.setattr(live, "ask", Script(ConnectionRefusedError(), then=gave(503)))
    monkeypatch.setattr(live, "WAKE_TIMEOUT", 0.3)
    with pytest.raises(SystemExit) as stopped:
        live.wake(BASE, lambda seconds: time.sleep(0.005))
    said, tries = str(stopped.value).split(" The last tries gave: ")
    assert said == f"{BASE}/health did not give the service's own answer within 0.3 seconds."
    assert tries == "503, 503, 503, 503, 503"  # the last five of many more


def test_a_certificate_that_cannot_be_verified_stops_the_wait_at_once(monkeypatch):
    """A Python without root certificates fails every request this way and no wait changes it."""
    refused = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] unable to get local issuer certificate")
    for failure in (urllib.error.URLError(refused), refused):  # urllib wraps it and http.client does not
        asked = Script(failure, then=UP)
        monkeypatch.setattr(live, "ask", asked)
        with pytest.raises(SystemExit) as stopped:
            live.wake(BASE, no_sleep)
        said = str(stopped.value)
        assert said.startswith(f"Python could not verify the certificate of {BASE}, so nothing was asked")
        assert "unable to get local issuer certificate" in said and "SSL_CERT_FILE" in said
        assert len(asked.asked) == 1  # not asked again

    other = [urllib.error.URLError(ssl.SSLError(1, "handshake failure")), ssl.SSLEOFError(8, "the connection closed"),
             urllib.error.URLError("no route")]
    monkeypatch.setattr(live, "ask", Script(*other, UP))
    assert live.wake(BASE, no_sleep)["seen"] == ["no connection"] * 3  # any other failure is still waited out
    assert live.unchecked(refused) and not any(live.unchecked(failure) for failure in other)


# ---------------------------------------------------------------------------
# The caller
# ---------------------------------------------------------------------------

def test_the_caller_returns_what_answered_returns(service):
    send = live.Caller()
    raw, seconds = send(service.base, "/recourse", BODY)
    assert raw == bench.answered(service.base, "/recourse", BODY)[0] and 0 < seconds < 30
    assert json.loads(send(service.base, "/health")[0]) == {"status": "ok"}
    assert (send.refused, send.resent, len(send.times)) == (0, 0, 1)  # /health is not counted against the limit


def test_the_caller_waits_once_the_window_is_full(monkeypatch):
    send, clock = caller(limit=3, window=60)

    def two_seconds(base, path, body=None, timeout=None):
        clock.now += 2 if path in live.LIMITED else 0
        return gave(200, b"{}")
    monkeypatch.setattr(live, "ask", two_seconds)
    for _ in range(3):  # answered at 2, 4 and 6 seconds
        send(BASE, "/score", BODY)
    assert clock.slept == []
    for _ in range(5):  # a path the limit does not count never waits and takes no room
        send(BASE, "/health")
    assert clock.slept == [] and len(send.times) == 3
    send(BASE, "/recourse", BODY)  # the fourth has to wait until 60 seconds after the first answer, at 62
    assert clock.slept == [pytest.approx(56.01)] and clock.now == pytest.approx(64.01)
    send(BASE, "/score", BODY)     # by 64 the second answer, from 4, no longer counts
    send(BASE, "/score", BODY)     # and by 66 neither does the third
    assert clock.slept == [pytest.approx(56.01)]
    send(BASE, "/score", BODY)     # now the three since 64 fill the window
    assert clock.slept == [pytest.approx(56.01), pytest.approx(56.01)]


def test_an_answer_stops_counting_exactly_one_window_later(monkeypatch):
    """The service's own limit forgets a request once it arrived a whole window ago. The caller
    does the same with its answers."""
    send, clock = caller(limit=1, window=60)
    monkeypatch.setattr(live, "ask", Script(then=gave(200, b"{}")))
    clock.now = 2.0
    send(BASE, "/score", BODY)
    clock.now = 62.0
    send(BASE, "/score", BODY)
    assert clock.slept == []
    clock.now = 121.5  # half a second too early for the next one
    send(BASE, "/score", BODY)
    assert clock.slept == [pytest.approx(0.51)]


def through(app, client: str = "1.2.3.4") -> tuple:
    """One request to /score straight into an ASGI app, from this address. Returns what ask()
    returns: the status, the body, no seconds and the seconds a Retry-After says to wait."""
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/score", "headers": [], "client": (client, 5000),
             "query_string": b"", "root_path": "", "scheme": "http", "server": ("test", 80), "http_version": "1.1"}
    asyncio.run(app(scope, receive, send))
    wait = dict(sent[0]["headers"]).get(b"retry-after")
    return sent[0]["status"], b"".join(message.get("body", b"") for message in sent[1:]), 0.0, float(wait) if wait else None


def into(app) -> int:
    """The status of one request to /score straight into an ASGI app."""
    return through(app)[0]


def test_going_by_the_answers_never_runs_into_the_services_limit(monkeypatch):
    """The service's own rate limit on a clock that moves by made up delays: up to 3 seconds on
    the way there, in the service and on the way back. The service counts a request when it
    arrives. The caller only knows when it sent the request and when the answer came."""
    rng, clock = np.random.default_rng(0), Clock()
    service_limit = RateLimit(PlainTextResponse("ok"), limit=4, window=60, paths={"/score"}, clock=clock)

    def far_away(base, path, body=None, timeout=None):
        there, work, back = rng.uniform(0, 3, 3)
        clock.now += there
        status = into(service_limit)
        clock.now += work + back
        return status, b"{}", there + work + back, None
    monkeypatch.setattr(live, "ask", far_away)
    send = live.Caller(4, 60, clock=clock, sleep=clock.sleep)
    for _ in range(300):
        send(BASE, "/score", BODY)
    assert send.refused == 0
    # and it does not wait longer than it has to: four requests in every 60 seconds plus the delays
    assert 74 * 60 < clock.now < 75 * (60.01 + 4 * 9)


def test_the_caller_keeps_under_a_real_limit(strict):
    send = live.Caller(5, 1.0)
    began = time.perf_counter()
    for _ in range(16):
        send(strict.base, "/score", BODY)
    assert send.refused == 0 and time.perf_counter() - began >= 3  # five a second: the sixteenth is in the fourth second
    assert 429 in [live.ask(strict.base, "/score", BODY)[0] for _ in range(6)]  # the limit was there all along


def test_a_429_is_waited_out_and_the_request_sent_again(monkeypatch):
    send, clock = caller()
    asked = Script(gave(429, wait=7.0), gave(429, wait=3.0), (200, b"the answer", 0.75, None))
    monkeypatch.setattr(live, "ask", asked)
    assert send(BASE, "/score", BODY) == (b"the answer", 0.75)  # the seconds of the try that was answered
    assert clock.slept == [7.0, 3.0]  # as long as the service said
    assert (send.refused, send.resent) == (2, 0) and asked.asked == [(BASE, "/score", BODY)] * 3
    assert list(send.times) == [0.0, 7.0, 10.0]  # every try takes room in the caller's own window

    send, clock = caller()
    monkeypatch.setattr(live, "ask", Script(gave(429), gave(429, wait=0.0), (200, b"the answer", 0.75, None)))
    send(BASE, "/score", BODY)
    assert clock.slept == [60.0, 0.0]  # the whole window when the service did not say how long

    send, clock = caller()
    asked = Script(then=gave(429, b"too many", wait=1.0))
    monkeypatch.setattr(live, "ask", asked)
    with pytest.raises(SystemExit) as stopped:
        send(BASE, "/score", BODY)
    assert str(stopped.value) == (f"{BASE}/score answered 429, so the measurement stopped and nothing was written:\ntoo many")
    assert clock.slept == [1.0] * live.REFUSALS and len(asked.asked) == live.REFUSALS + 1 == 11


FAILURES = [ConnectionResetError("reset"), http.client.RemoteDisconnected("hung up"), TimeoutError("timed out"),
            urllib.error.URLError("no route"), gave(502, b"bad gateway"), gave(503, b"unavailable"), gave(504, b"timeout")]


@pytest.mark.parametrize("failure", FAILURES, ids=lambda failure: str(failure)[:30])
def test_a_failed_connection_or_a_proxys_answer_is_tried_again(monkeypatch, failure):
    woken = []
    monkeypatch.setattr(live, "wake", lambda base, sleep: woken.append((base, sleep)))
    send, clock = caller()
    monkeypatch.setattr(live, "ask", Script(failure, failure, (200, b"the answer", 0.75, None)))
    assert send(BASE, "/recourse", BODY) == (b"the answer", 0.75)
    assert clock.slept == [live.PAUSE] * 2 and woken == [(BASE, clock.sleep)] * 2  # it waits for the service to be back
    assert (send.refused, send.resent, len(send.times)) == (0, 2, 3)

    send, clock = caller()
    asked = Script(then=failure)
    monkeypatch.setattr(live, "ask", asked)
    with pytest.raises(SystemExit) as stopped:
        send(BASE, "/recourse", BODY)
    what = "could not be reached" if isinstance(failure, BaseException) else f"answered {failure[0]}"
    assert str(stopped.value).startswith(f"{BASE}/recourse {what}, so the measurement stopped and nothing was written:\n")
    assert len(asked.asked) == live.TRIES == 3 and send.resent == 2


@pytest.mark.parametrize("status", [400, 403, 404, 422, 500, 524])
def test_any_other_answer_stops_the_measurement_at_once(monkeypatch, status):
    send, clock = caller()
    asked = Script(then=gave(status, b"x" * 600))
    monkeypatch.setattr(live, "ask", asked)
    with pytest.raises(SystemExit) as stopped:
        send(BASE, "/score", BODY)
    assert str(stopped.value) == (f"{BASE}/score answered {status}, so the measurement stopped and nothing was "
                                  "written:\n" + "x" * 500)
    assert len(asked.asked) == 1 and clock.slept == [] and (send.refused, send.resent) == (0, 0)


# ---------------------------------------------------------------------------
# What the service says about itself
# ---------------------------------------------------------------------------

def test_the_grid_size_is_read_off_the_docs_page(service):
    assert live.facts(service.base) == {"steps": 5}


def as_json(answer) -> tuple:
    return 200, json.dumps(answer).encode(), 0.1, None


def test_a_service_with_other_models_or_cutoffs_is_not_measured(monkeypatch, service):
    models = json.loads(bench.ask(service.base, "/models")[1])
    docs = json.loads(bench.ask(service.base, "/openapi.json")[1])
    monkeypatch.setattr(live, "ask", Script(as_json(models), as_json(docs)))
    assert live.facts(BASE) == {"steps": 5}

    def other(change) -> dict:
        listed = json.loads(json.dumps(models))
        change(listed["models"])
        return listed
    no_grid = json.loads(json.dumps(docs))
    no_grid["info"]["description"] = "Some other API"
    wrong = [
        (as_json(other(lambda listed: listed[1].update(approval_cutoff=listed[1]["approval_cutoff"] + 1e-9))), as_json(docs)),
        (as_json(other(lambda listed: listed[0].update(name="linear_regression"))), as_json(docs)),
        (as_json(other(lambda listed: listed.pop())), as_json(docs)),
        (as_json(other(lambda listed: listed.reverse())), as_json(docs)),
        (as_json({"status": "ok"}), as_json(docs)),
        (as_json([1, 2]), as_json(docs)),
        (gave(200, b"<html>not the API</html>"), as_json(docs)),
        (gave(404, json.dumps(models).encode()), as_json(docs)),
        (as_json(models), as_json(no_grid)),
        (as_json(models), as_json({"openapi": "3.1.0"})),
        (as_json(models), gave(404, json.dumps(docs).encode())),
    ]
    for listed, page in wrong:
        asked = Script(listed, page, then=page)
        monkeypatch.setattr(live, "ask", asked)
        with pytest.raises(SystemExit) as stopped:
            live.facts(BASE)
        assert str(stopped.value) == (f"The service at {BASE} does not have this repo's four models with their cutoffs, "
                                      "so its answers would not be this repo's. Nothing was measured.")
        assert [path for _, path, _ in asked.asked][0] == "/models"


def test_round_trips_are_requests_to_health():
    took = iter([0.11, 0.25, 0.13])
    asked = []
    assert live.round_trips(BASE, lambda base, path: asked.append((base, path)) or (b"{}", next(took)), n=3) == [0.11, 0.25, 0.13]
    assert asked == [(BASE, "/health")] * 3 and live.ROUND_TRIPS == 20


# ---------------------------------------------------------------------------
# Leaving the service alone
# ---------------------------------------------------------------------------

def test_a_first_answer_counts_as_waking_from_sleep_when_it_is_slow():
    assert live.asleep({"seconds": 48.2}) and live.asleep({"seconds": live.ASLEEP + 0.01})
    assert not live.asleep({"seconds": live.ASLEEP}) and not live.asleep({"seconds": 0.3})


def resting(monkeypatch, *seconds) -> tuple:
    """rest() with wake() answering after these seconds in turn. Returns what happened in order."""
    happened, took = [], iter(seconds)
    monkeypatch.setattr(live, "wake", lambda base, sleep: happened.append("wake") or {"seconds": next(took), "seen": ["502"]})
    return live.rest(BASE, 17, lambda waited: happened.append(waited)), happened


def test_the_service_is_left_alone_and_then_woken(monkeypatch, capsys):
    rested, happened = resting(monkeypatch, 48.2)
    assert rested == {"seconds": 48.2, "seen": ["502"], "minutes": 17, "rests": 1}
    assert happened == [17 * 60, "wake"]
    assert "Leaving the service alone for 17 minutes" in capsys.readouterr().out


def test_a_service_that_was_still_awake_is_left_alone_once_more(monkeypatch, capsys):
    rested, happened = resting(monkeypatch, 0.3, 51.0)
    assert rested == {"seconds": 51.0, "seen": ["502"], "minutes": 17, "rests": 2}
    assert happened == [17 * 60, "wake", 17 * 60, "wake"]
    assert "answered in 0.3 seconds, so it had not gone to sleep" in capsys.readouterr().out

    rested, happened = resting(monkeypatch, 0.3, 0.2, 99.0)  # and not a third time
    assert rested == {"seconds": 0.2, "seen": ["502"], "minutes": 17, "rests": 2}
    assert happened == [17 * 60, "wake", 17 * 60, "wake"] and live.RESTS == 2


# ---------------------------------------------------------------------------
# Trying the rate limit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("status, raw, wait, what", [
    (200, A_SCORE, None, SCORED),
    (200, A_SCORE, 5.0, SCORED),                              # a proxy can put a Retry-After on any answer
    (200, b"<html>one moment</html>", None, UNCLEAR),         # a page in place of the answer
    (200, b'{"status":"ok"}', None, UNCLEAR),
    (200, b"[1, 2]", None, UNCLEAR),
    (429, A_REFUSAL, 58.0, REFUSED),
    (429, A_REFUSAL, 0.0, REFUSED),
    (429, A_REFUSAL, None, TURNED_AWAY),                      # the service always says how long to wait
    (429, b"<html>rate limited</html>", 30.0, TURNED_AWAY),   # a proxy's own 429
    (429, b'{"errors":"too many"}', 30.0, TURNED_AWAY),
    (429, b"[]", 30.0, TURNED_AWAY),
    (429, b"", 30.0, TURNED_AWAY),
    (403, b"<html>error 1000</html>", None, TURNED_AWAY),
    (400, A_REFUSAL, 58.0, TURNED_AWAY),                      # only a 429 is the service's refusal for too many requests
    (403, A_REFUSAL, 58.0, TURNED_AWAY),
    (422, b'{"errors":[]}', None, TURNED_AWAY),
    (499, b"", None, TURNED_AWAY),
    (500, A_SCORE, None, UNCLEAR),
    (502, b"bad gateway", None, UNCLEAR),
    (301, b"", None, UNCLEAR),
    (399, b"", None, UNCLEAR),
    (None, b"", None, UNCLEAR),                               # no connection
    (200, b"\xff", None, UNCLEAR),
])
def test_what_a_score_request_got(status, raw, wait, what):
    assert live.got(status, raw, wait) == what


def test_asking_for_a_score(monkeypatch):
    lost = [ConnectionResetError("reset"), http.client.RemoteDisconnected("gone"), urllib.error.URLError("no route")]
    asked = Script(SCORE, REFUSAL, gave(403, b"<html>error 1000</html>"), gave(503), *lost)
    monkeypatch.setattr(live, "ask", asked)
    body, claim = {"model": "logistic_regression"}, {CF: "203.0.113.7"}
    assert live.ask_for_a_score(BASE, body) == (SCORED, 200)
    assert live.ask_for_a_score(BASE, body, claim) == (REFUSED, 429)
    assert [live.ask_for_a_score(BASE, body) for _ in range(5)] == [(TURNED_AWAY, 403), (UNCLEAR, 503)] + [(UNCLEAR, None)] * 3
    assert asked.asked == [(BASE, "/score", body)] * 7 and asked.headers == [None, claim] + [None] * 5


def test_the_limit_is_tried_after_a_window_of_silence_with_the_cheapest_model(monkeypatch):
    happened = []

    def asked(base, path, body=None, timeout=None):
        happened.append((base, path, body))
        return SCORE if len(happened) < 4 else gave(429, A_REFUSAL, wait=42.0)
    monkeypatch.setattr(live, "ask", asked)
    tried = live.try_the_limit(BASE, PEOPLE[0], limit=30, window=60.0, sleep=happened.append)
    assert happened[0] == 60.0  # first the wait, so that no earlier request still counts
    assert happened[1:] == [(BASE, "/score", dict(model="logistic_regression", **PEOPLE[0]))] * 3
    assert tried.pop("seconds") >= 0
    assert tried == {"answered": 2, "status": 429, "own": True, "retry_after": 42.0, "claimed": None}


def test_a_caller_refused_at_exactly_its_limit_then_claims_another_address(monkeypatch):
    asked = Script(SCORE, SCORE, SCORE, REFUSAL, gave(403, b"<html>error 1000</html>"), REFUSAL, REFUSAL)
    monkeypatch.setattr(live, "ask", asked)
    tried = live.try_the_limit(BASE, PEOPLE[0], limit=3, window=60.0, sleep=no_sleep)
    assert tried.pop("seconds") >= 0
    assert tried == {"answered": 3, "status": 429, "own": True, "retry_after": 58.0,
                     "claimed": {"claims": {CF: (TURNED_AWAY, 403), XFF: (REFUSED, 429)}, "after": (REFUSED, 429)}}
    # the two claims come right after the refusal, each alone in its header. The last request claims nothing
    assert asked.asked == [(BASE, "/score", dict(model="logistic_regression", **PEOPLE[0]))] * 7
    assert asked.headers == [None] * 4 + [{CF: "203.0.113.7"}, {XFF: "203.0.113.7"}, None]
    assert (CF, XFF, live.MADE_UP) == ("CF-Connecting-IP", "X-Forwarded-For", "203.0.113.7")


def test_the_claims_report_whatever_came_back(monkeypatch):
    body = dict(model="logistic_regression", **PEOPLE[0])
    monkeypatch.setattr(live, "ask", Script(SCORE, ConnectionResetError("reset"), gave(502)))
    assert live.claim_another_address(BASE, body) == {"claims": {CF: (SCORED, 200), XFF: (UNCLEAR, None)}, "after": (UNCLEAR, 502)}


@pytest.mark.parametrize("limit, answers, found", [
    (30, [SCORE, SCORE, REFUSAL], (2, 429, True)),                     # refused early: others may be counted with this caller
    (2, [SCORE, SCORE, SCORE, REFUSAL], (3, 429, True)),               # refused late
    (2, [SCORE, SCORE, gave(429, b"<html>slow down</html>", 5.0)], (2, 429, False)),  # a refusal that is not the service's
    (2, [SCORE, SCORE, gave(429, A_REFUSAL)], (2, 429, False)),
    (2, [SCORE, SCORE, gave(503)], (2, 503, False)),
    (2, [SCORE, SCORE, ConnectionResetError()], (2, None, False)),
], ids=["fewer", "more", "a proxy's 429", "no wait given", "a 503", "no connection"])
def test_no_address_is_claimed_unless_the_limit_held(monkeypatch, limit, answers, found):
    asked = Script(*answers, then=SCORE)
    monkeypatch.setattr(live, "ask", asked)
    tried = live.try_the_limit(BASE, PEOPLE[0], limit=limit, window=60.0, sleep=no_sleep)
    assert (tried["answered"], tried["status"], tried["own"]) == found and tried["claimed"] is None
    assert len(asked.asked) == len(answers) and not live.held(tried, limit)


def test_the_limit_held_when_exactly_as_many_were_answered_and_the_service_refused_the_next():
    assert live.held({"answered": 30, "own": True}, 30)
    assert not live.held({"answered": 30, "own": False}, 30)
    assert not live.held({"answered": 29, "own": True}, 30) and not live.held({"answered": 31, "own": True}, 30)


def test_the_limit_is_not_tried_forever(monkeypatch):
    asked = Script(then=gave(200, A_SCORE, wait=5.0))
    monkeypatch.setattr(live, "ask", asked)
    tried = live.try_the_limit(BASE, PEOPLE[0], limit=30, window=60.0, sleep=no_sleep)
    assert tried.pop("seconds") >= 0 and len(asked.asked) == 40 == 30 + live.EXTRA
    assert tried == {"answered": 40, "status": 200, "own": False, "retry_after": None, "claimed": None}


@pytest.mark.parametrize("ending, status", [(gave(503), 503), (gave(500), 500), (ConnectionResetError(), None),
                                            (http.client.RemoteDisconnected("gone"), None)])
def test_the_try_ends_when_something_else_goes_wrong(monkeypatch, ending, status):
    monkeypatch.setattr(live, "ask", Script(SCORE, SCORE, ending, then=SCORE))
    tried = live.try_the_limit(BASE, PEOPLE[0], limit=30, window=60.0, sleep=no_sleep)
    assert (tried["answered"], tried["status"], tried["own"], tried["retry_after"], tried["claimed"]) == (2, status, False, None, None)


def claimed(cf=(REFUSED, 429), xff=(REFUSED, 429), after=(REFUSED, 429)) -> dict:
    return {"claims": {CF: cf, XFF: xff}, "after": after}


def test_when_the_claims_show_that_a_caller_cannot_choose():
    assert live.could_not_choose(claimed())
    assert live.could_not_choose(claimed(cf=(TURNED_AWAY, 403)))  # turned away in front of the service is not getting through
    assert live.could_not_choose(claimed(cf=(TURNED_AWAY, 403), xff=(TURNED_AWAY, 400)))
    for one in ((SCORED, 200), (UNCLEAR, None), (UNCLEAR, 502)):
        assert not live.could_not_choose(claimed(cf=one)) and not live.could_not_choose(claimed(xff=one))
    # a caller that is no longer refused afterwards was not at its limit all along, so nothing is shown
    for after in ((SCORED, 200), (TURNED_AWAY, 403), (UNCLEAR, None)):
        assert not live.could_not_choose(claimed(after=after))
    assert not live.could_not_choose(None)


@pytest.mark.parametrize("settings, scored", [
    (NOBODY, []),
    ({}, [XFF]),                                # uvicorn as it starts believes the X-Forwarded-For of a caller on its own machine
    ({**NOBODY, "CLIENT_HEADER": CF}, [CF]),    # the header is named with no proxy in front to set it, so the caller sets it
], ids=["believes no header", "believes X-Forwarded-For", "believes CF-Connecting-IP"])
def test_the_limit_and_the_claims_on_a_real_service(settings, scored):
    local = Local(SEARCH_STEPS=5, RATE_LIMIT=5, RATE_WINDOW=4, **settings)
    waited = []
    try:
        tried = live.try_the_limit(local.base, PEOPLE[0], limit=5, window=4.0, sleep=waited.append)
    finally:
        local.stop()
    assert waited == [4.0] and 0 < tried.pop("seconds") < 4 and 1 <= tried.pop("retry_after") <= 4
    found = tried.pop("claimed")
    assert tried == {"answered": 5, "status": 429, "own": True}
    assert found == claimed(**{name: (SCORED, 200) for name, header in (("cf", CF), ("xff", XFF)) if header in scored})
    assert live.could_not_choose(found) == (not scored)


# ---------------------------------------------------------------------------
# Holding the limit
# ---------------------------------------------------------------------------

def test_holding_the_limit_keeps_this_caller_at_it_while_another_still_gets_through(monkeypatch, capsys):
    """The service's own rate limit on a made up clock: 4 requests a minute. Every request takes
    a tenth of a second."""
    clock, other = Clock(), []
    service_limit = RateLimit(PlainTextResponse(A_SCORE), limit=4, window=60, paths={"/score"}, clock=clock)

    def asked(base, path, body=None, timeout=None, headers=None):
        clock.now += 0.1
        return through(service_limit)
    monkeypatch.setattr(live, "ask", asked)
    body = dict(model="logistic_regression", **PEOPLE[0])
    assert [live.ask_for_a_score(BASE, body)[0] for _ in range(5)] == [SCORED] * 4 + [REFUSED]  # at the limit, as after the try

    def beat(seconds):
        """Whenever the script rests, this caller would be refused. A refused request takes no
        room, so asking changes nothing. A second address asks every 20 seconds and gets through."""
        assert seconds == live.BEAT == 1.0 and through(service_limit)[0] == 429
        if clock.now >= 20 * (len(other) + 1):
            other.append(through(service_limit, client="5.6.7.8")[0])
        clock.sleep(seconds)
    hold = live.hold_the_limit(BASE, PEOPLE[0], limit=4, minutes=3, sleep=beat, clock=clock)

    # The first four stop counting 60 seconds after they were sent and the next round takes their
    # room at once: four more are scored about a minute in and four more about two minutes in.
    # Every round ends on a refusal, 163 of them a second apart.
    assert hold == {"seconds": pytest.approx(180.1), "refused": 163, "scored": 8, "lost": None}
    assert other == [200] * 8 and len(service_limit.recent["1.2.3.4"]) == 4
    told = capsys.readouterr().out.splitlines()
    assert len(told) == 5 and live.TELL == 30.0  # a line every half minute
    assert [line.split("  ", 1)[1] for line in told[:2]] == ["still at the limit, 29 requests refused so far",
                                                             "still at the limit, 56 requests refused so far"]
    assert all(len(line.split("  ")[0]) == len("03:41:10") for line in told)


def test_a_hold_of_no_time_asks_nothing(monkeypatch):
    asked = Script(then=REFUSAL)
    monkeypatch.setattr(live, "ask", asked)
    assert live.hold_the_limit(BASE, PEOPLE[0], limit=30, minutes=0, sleep=no_sleep) == {
        "seconds": pytest.approx(0, abs=1), "refused": 0, "scored": 0, "lost": None}
    assert asked.asked == []


def holding(monkeypatch, *answers, then=None, limit=3, minutes=5) -> tuple:
    """hold_the_limit() on a made up clock with these answers. Returns what it returned and the stand-in for ask()."""
    asked, clock = Script(*answers, then=then), Clock()
    monkeypatch.setattr(live, "ask", asked)
    return live.hold_the_limit(BASE, PEOPLE[0], limit=limit, minutes=minutes, sleep=clock.sleep, clock=clock), asked


def test_room_that_opens_is_used_at_once_so_every_round_ends_on_a_refusal(monkeypatch, capsys):
    hold, asked = holding(monkeypatch, REFUSAL, SCORE, SCORE, REFUSAL, then=REFUSAL, minutes=0.1)
    assert hold == {"seconds": 6.0, "refused": 6, "scored": 2, "lost": None}  # six rounds a second apart
    assert asked.asked == [(BASE, "/score", dict(model="logistic_regression", **PEOPLE[0]))] * 8 and asked.headers == [None] * 8
    assert capsys.readouterr().out == ""  # too short for a line of progress


@pytest.mark.parametrize("ending, lost", [(gave(403, b"blocked"), (TURNED_AWAY, 403)), (gave(429, b"slow down", 9.0), (TURNED_AWAY, 429)),
                                          (gave(502), (UNCLEAR, 502)), (ConnectionResetError(), (UNCLEAR, None))])
def test_the_hold_ends_when_a_round_does_not_end_in_the_services_refusal(monkeypatch, ending, lost):
    hold, asked = holding(monkeypatch, REFUSAL, REFUSAL, SCORE, ending, then=REFUSAL)
    assert hold == {"seconds": 2.0, "refused": 2, "scored": 1, "lost": lost} and len(asked.asked) == 4


def test_the_hold_ends_when_the_service_stops_refusing(monkeypatch):
    hold, asked = holding(monkeypatch, REFUSAL, then=SCORE, limit=3)
    assert hold == {"seconds": 1.0, "refused": 1, "scored": 13, "lost": (SCORED, 200)}
    assert len(asked.asked) == 1 + 3 + live.EXTRA  # not asked forever


def test_ctrl_c_ends_the_hold_early(monkeypatch):
    clock = Clock()

    def interrupted(seconds):
        clock.sleep(seconds)
        if len(clock.slept) == 3:
            raise KeyboardInterrupt
    monkeypatch.setattr(live, "ask", Script(then=REFUSAL))
    hold = live.hold_the_limit(BASE, PEOPLE[0], limit=30, minutes=5, sleep=interrupted, clock=clock)
    assert hold == {"seconds": 3.0, "refused": 3, "scored": 0, "lost": None}


def test_the_limit_is_held_on_a_real_service(monkeypatch):
    local = Local(SEARCH_STEPS=5, RATE_LIMIT=5, RATE_WINDOW=1, **NOBODY)
    monkeypatch.setattr(live, "BEAT", 0.1)
    try:
        assert live.held(live.try_the_limit(local.base, PEOPLE[0], limit=5, window=1.0, sleep=no_sleep), 5)
        hold = live.hold_the_limit(local.base, PEOPLE[0], limit=5, minutes=2.5 / 60)
    finally:
        local.stop()
    # five a second get through, so in two and a half seconds the room of the first five opens at least once
    assert hold["lost"] is None and 2.5 <= hold["seconds"] < 6 and 5 <= hold["scored"] <= 15 and hold["refused"] >= 5


# ---------------------------------------------------------------------------
# The tables and the sentences
# ---------------------------------------------------------------------------

AWAKE = {"seconds": 0.31, "seen": []}
SLEPT = {"seconds": 48.2, "seen": ["502", "502", "no connection"], "minutes": 17.0, "rests": 1}
STAYED_UP = {"seconds": 0.28, "seen": [], "minutes": 17.0, "rests": 2}
FIRSTS = {"before": {"/score": 0.44, "/recourse": 4.56}, "after": {"/score": 0.95, "/recourse": 5.04}}
TRIPS = [0.21, 0.19, 0.2, 0.35, 0.18]
CLAIMED = claimed(cf=(TURNED_AWAY, 403))
TRIED = {"answered": 30, "status": 429, "own": True, "retry_after": 58.0, "seconds": 9.4, "claimed": CLAIMED}
ONE_ADDRESS = ("The automated run tested one address. What a second address gets while this one is refused cannot be "
               "seen from one machine and has to be checked separately.")
FACTS = {"base": BASE, "steps": 26, "date": "2026-12-08", "time": "05:10", "limit": 30, "window": 60.0, "refused": 0, "resent": 1}


def test_the_trip_table():
    assert live.trip_table(TRIPS).to_dict("list") == {
        "request": ["GET /health"], "requests": [5], "median seconds": ["0.20"], "slowest": ["0.35"]}


def test_the_wake_table():
    table = live.wake_table({"before": AWAKE, "after": SLEPT}, FIRSTS)
    assert table.to_dict("list") == {
        "measure": ["minutes the service was left alone before it", "seconds until /health answered",
                    "counted as waking from sleep (more than 5 seconds)",
                    "seconds for the first /score, under Gradient boosting (XGBoost)",
                    "seconds for the first /recourse, under Gradient boosting (XGBoost)"],
        "first contact": ["not known", "0.31", "no", "0.44", "4.56"],
        "after being left alone": ["17", "48.20", "yes", "0.95", "5.04"]}
    asleep_at_first = live.wake_table({"before": SLEPT, "after": dict(STAYED_UP, minutes=0.5)}, FIRSTS)
    assert asleep_at_first["first contact"].tolist()[:3] == ["not known", "48.20", "yes"]
    assert asleep_at_first["after being left alone"].tolist()[:3] == ["0.5", "0.28", "no"]


def test_what_came_back_while_the_service_woke():
    assert live.while_waking(SLEPT) == "Before the service's own answer `/health` gave: 502 (2 times), no connection (once)."
    assert live.while_waking({"seconds": 50.0, "seen": []}) == (
        "The request that woke the service was held until the service could answer it. Nothing else came back first.")


def test_the_notes_on_waking():
    assert live.waking_notes({"before": AWAKE, "after": SLEPT}) == live.while_waking(SLEPT)
    assert live.waking_notes({"before": AWAKE, "after": dict(SLEPT, rests=2)}) == (
        "After the first 17 minutes the service was still awake, so it was left alone for 17 more. " + live.while_waking(SLEPT))
    assert live.waking_notes({"before": SLEPT, "after": STAYED_UP}) == (
        "After the first 17 minutes the service was still awake, so it was left alone for 17 more. "
        "**The service did not go to sleep.** After 17 minutes without a request it still answered at once, "
        "so no wake from sleep was timed after the wait.")
    assert live.waking_notes({"before": AWAKE, "after": dict(STAYED_UP, rests=1)}).startswith("**The service did not go to sleep.**")


def test_counting_in_words():
    assert [live.were(count, "request") for count in (0, 1, 2, 30)] == [
        "no request was", "1 request was", "2 requests were", "30 requests were"]


def test_what_trying_the_limit_found():
    def said(**found) -> str:
        return live.limit_sentence({**TRIED, **found}, 30, 60.0)
    assert said() == ("30 requests were answered and the next one got a 429 that said to wait 58 seconds. "
                      "So the limit of 30 requests in 60 seconds held for this caller.")
    assert said(retry_after=None).startswith("30 requests were answered and the next one got a 429. So the limit")
    assert said(answered=12) == (
        "12 requests were answered and the next one got a 429 that said to wait 58 seconds. That is fewer than the 30 "
        "the limit allows one caller. Either the service counted requests from elsewhere together with these or its "
        "limit is set lower.")
    assert said(answered=1).startswith("1 request was answered and the next one got a 429")
    assert said(answered=0).startswith("The first request already got a 429 that said to wait 58 seconds. That is fewer")
    assert said(answered=37) == (
        "37 requests were answered and the next one got a 429 that said to wait 58 seconds. That is more than the 30 "
        "the limit allows one caller. Either the service's limit is set higher or it did not count all of these as "
        "one caller's.")
    assert said(answered=40, status=200, retry_after=None) == (
        "All 40 were answered within 9 seconds and none was refused. Either the service's limit is set higher than 30 "
        "or it does not count these requests as one caller's.")
    assert said(answered=40, status=200, retry_after=None, seconds=75.2) == (
        "All 40 were answered, but sending them took 75 seconds. That is longer than the 60 seconds the limit looks "
        "back, so this says nothing about the limit.")
    assert said(answered=40, status=200, seconds=60.0).startswith("All 40 were answered within 60 seconds")
    assert said(answered=7, status=None) == (
        "The check stopped after 7 answers, because the connection failed. It says nothing about the limit.")
    assert said(answered=7, status=503) == (
        "The check stopped after 7 answers, because `/score` answered 503. It says nothing about the limit.")
    assert said(answered=7, status=None, seconds=75.2).startswith("The check stopped after 7 answers, because the connection")
    assert said(retry_after=0.0).startswith("30 requests were answered and the next one got a 429 that said to wait 0 seconds.")
    # a 429 from a proxy in front of the service says nothing about the service's limit, wherever it came
    for answered in (12, 30, 37):
        assert said(answered=answered, own=False) == (
            f"The check stopped after {answered} answers, because `/score` answered 429 and that was not the service's "
            "own refusal. It says nothing about the limit.")


def test_what_a_request_got_in_words():
    assert live.came_back(SCORED, 200) == "was scored"
    assert live.came_back(REFUSED, 429) == "was refused by the service with a 429 of its own"
    assert live.came_back(TURNED_AWAY, 403) == "got a 403 and no score"
    assert live.came_back(UNCLEAR, 502) == "got a 502 that was neither a score nor a refusal"
    assert live.came_back(UNCLEAR, None) == "got no answer"


def test_what_the_claims_found():
    refused = "was refused by the service with a 429 of its own."
    still = "After them the request with neither header was still refused."
    assert live.claims_sentence(claimed()) == (
        f"The request with `CF-Connecting-IP` {refused} The request with `X-Forwarded-For` {refused} {still} "
        "So neither header let this caller pass as another one.")
    assert live.claims_sentence(CLAIMED) == (
        f"The request with `CF-Connecting-IP` got a 403 and no score. The request with `X-Forwarded-For` {refused} {still} "
        "So neither header let this caller pass as another one.")
    assert live.claims_sentence(claimed(xff=(SCORED, 200))) == (
        f"The request with `CF-Connecting-IP` {refused} The request with `X-Forwarded-For` was scored. {still} "
        "**So a caller at its limit can get past it by writing another address into `X-Forwarded-For`.**")
    assert live.claims_sentence(claimed(cf=(SCORED, 200), xff=(SCORED, 200))).endswith(
        f"{still} **So a caller at its limit can get past it by writing another address into `CF-Connecting-IP` or "
        "`X-Forwarded-For`.**")
    # one that is scored settles it, whatever the other got
    assert live.claims_sentence(claimed(cf=(SCORED, 200), xff=(UNCLEAR, None))).endswith("another address into `CF-Connecting-IP`.**")
    assert live.claims_sentence(claimed(cf=(UNCLEAR, None))) == (
        f"The request with `CF-Connecting-IP` got no answer. The request with `X-Forwarded-For` {refused} {still} "
        "That leaves open whether a caller can pass as another one.")
    assert live.claims_sentence(claimed(xff=(UNCLEAR, 502))).endswith(
        f"The request with `X-Forwarded-For` got a 502 that was neither a score nor a refusal. {still} "
        "That leaves open whether a caller can pass as another one.")
    for after, words in (((SCORED, 200), "was scored"), ((TURNED_AWAY, 403), "got a 403 and no score"), ((UNCLEAR, None), "got no answer")):
        for found in (claimed(after=after), claimed(xff=(SCORED, 200), after=after)):  # then even a scored claim shows nothing
            said = live.claims_sentence(found)
            assert said.endswith(f" After them the request with neither header {words}, so this caller was no longer at "
                                 "its limit and these requests show nothing.")
            assert "So " not in said and "still refused" not in said
    assert live.claims_sentence(None) == ("No request that claims another address was sent, because the service had not "
                                          "refused this caller at exactly its limit.")


def test_what_holding_the_limit_did():
    assert live.hold_sentence({"seconds": 300.4, "refused": 288, "scored": 150, "lost": None}) == (
        "This machine was kept at the limit for 5.0 minutes: 288 requests were refused and 150 requests were scored. "
        "Each one that was scored had used room that had just opened and the request after it was refused again.")
    assert live.hold_sentence({"seconds": 42.0, "refused": 1, "scored": 0, "lost": None}).startswith(
        "This machine was kept at the limit for 0.7 minutes: 1 request was refused and no request was scored.")
    assert live.hold_sentence({"seconds": 71.6, "refused": 70, "scored": 31, "lost": (TURNED_AWAY, 403)}) == (
        "After 72 seconds a request got a 403 and no score where the service's own refusal was expected, so this machine "
        "was no longer kept at the limit. Until then 70 requests were refused and 31 requests were scored.")
    assert live.hold_sentence({"seconds": 3.0, "refused": 2, "scored": 40, "lost": (SCORED, 200)}).startswith(
        "After 3 seconds a request was scored where the service's own refusal was expected")


HEADINGS = ["# API benchmark on the live service", "## The round trip alone", "## Time for one /score",
            "## Time for one /recourse", "## How many searches fit in a minute", "## Waking from sleep"]


def test_the_report_when_the_service_slept():
    woke = {"before": AWAKE, "after": SLEPT}
    text = live.report(TIMINGS, TRIPS, woke, FIRSTS, COMPARED, CHECKED_BEFORE, CHECKED_AFTER, TRIED, FACTS)
    assert [line for line in text.splitlines() if line.startswith("#")] == HEADINGS + [
        "## The same answers after the sleep", "## The rate limit"]
    assert f"where it is deployed: {BASE}, a free web service on Render. {TIMINGS['applicant'].nunique()} applicants" in text
    assert "left alone for 17 minutes, because Render puts a free service to sleep after 15 minutes" in text
    assert "A request woke it and every request was sent a second time." in text
    assert (f"Made by `python -m src.api_live {BASE}` on 2026-12-08, starting at 05:10 UTC. The service's docs page said "
            "its search uses up to 26 values per feature.") in text
    assert "taken to be 30 requests in any 60 seconds" in text and "more than 5 seconds as waking from sleep" in text
    assert "Every request of the first run was sent again after the service woke" in text
    assert "Each suggestion returned before the sleep was also sent to `/score`" in text
    assert ("During the two runs no request was answered with a 429 and 1 request was sent again after the connection "
            "failed or a proxy answered in place of the service. At the end the script sent nothing for 60 seconds and "
            "then sent `/score` requests in a row until one was refused, 40 at most.") in text
    assert live.limit_sentence(TRIED, 30, 60.0) + "\n\nA caller who could pass as another address would get around the limit." in text
    assert ("the script sends two more `/score` requests that each claim to come from 203.0.113.7, an address from a "
            "range set aside for examples: one in the `CF-Connecting-IP` header and one in the `X-Forwarded-For` header. "
            "Then it sends one more request with neither header.\n\n" + live.claims_sentence(CLAIMED)) in text
    assert "got a 403 and no score" in text and "So neither header let this caller pass as another one." in text
    assert text.endswith(live.claims_sentence(CLAIMED) + "\n\n" + ONE_ADDRESS + "\n")
    assert live.waking_notes(woke) in text and live.what_differed(COMPARED, "the sleep") in text
    assert "3 of the 8 answers changed across the sleep." in text
    # every table is in the report with its numbers written as given: 4.00 stays 4.00
    again = bench.restart_table(COMPARED, CHECKED_BEFORE, CHECKED_AFTER, "the sleep")
    tables = {"## The round trip alone": live.trip_table(TRIPS), "## Time for one /score": bench.score_table(TIMINGS),
              "## Time for one /recourse": bench.recourse_table(TIMINGS),
              "## How many searches fit in a minute": bench.pace_table(TIMINGS),
              "## Waking from sleep": live.wake_table(woke, FIRSTS), "## The same answers after the sleep": again}
    for heading, table in tables.items():
        assert cells(text, heading) == table.astype(str).values.tolist()
        assert not {"nan", "None", ""} & {cell for row in cells(text, heading) for cell in row}
    assert ["Gradient boosting (XGBoost)", SUGGESTIONS, "2", "4.00", "5.00"] in cells(text, "## Time for one /recourse")
    assert list(again.columns) == ["model", "answers compared", "same after the sleep", "suggestions",
                                   "same risk from /score before the sleep", "same risk from /score after it"]
    # the table's own heading names the sleep too
    assert " same after the sleep |" in text and " same risk from /score before the sleep |" in text


def test_the_report_when_the_service_stayed_awake():
    woke = {"before": AWAKE, "after": STAYED_UP}
    facts = dict(FACTS, refused=3, resent=0, limit=10, window=30.0)
    tried = dict(TRIED, answered=40, status=200, own=False, retry_after=None, claimed=None)  # and its limit did not hold
    text = live.report(TIMINGS, TRIPS, woke, FIRSTS, COMPARED.assign(gap=0.0), CHECKED_BEFORE, CHECKED_AFTER, tried, facts)
    assert [line for line in text.splitlines() if line.startswith("#")] == HEADINGS + [
        "## The same answers after the wait", "## The rate limit"]
    assert "It did not go to sleep. Every request was sent a second time all the same." in text
    assert "A request woke it" not in text and "after the service woke" not in text and "the sleep" not in text
    assert "The service did not go to sleep, so this compares two runs on the same running service." in text
    assert "Each suggestion returned before the wait was also sent" in text
    assert "Every answer after the wait was byte for byte the answer before it." in text
    assert "**The service did not go to sleep.**" in text
    assert "taken to be 10 requests in any 30 seconds" in text
    assert ("During the two runs 3 requests were answered with a 429 and no request was sent again after the connection "
            "failed or a proxy answered in place of the service. At the end the script sent nothing for 30 seconds and "
            "then sent `/score` requests in a row until one was refused, 20 at most.") in text
    assert live.limit_sentence(tried, 10, 30.0) in text and "All 40 were answered within 9 seconds and none was refused." in text
    assert text.endswith("Then it sends one more request with neither header.\n\nNo request that claims another address was "
                         "sent, because the service had not refused this caller at exactly its limit.\n\n" + ONE_ADDRESS + "\n")
    again = bench.restart_table(COMPARED.assign(gap=0.0), CHECKED_BEFORE, CHECKED_AFTER, "the wait")
    assert cells(text, "## The same answers after the wait") == again.astype(str).values.tolist()
    assert " same after the wait |" in text and " same risk from /score before the wait |" in text


# ---------------------------------------------------------------------------
# The whole measurement
# ---------------------------------------------------------------------------

def test_the_whole_measurement_against_a_real_service_that_goes_away_and_comes_back(tmp_path, monkeypatch, capsys):
    local = Local(SEARCH_STEPS=5, RATE_LIMIT=30, RATE_WINDOW=3, **NOBODY)
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        if seconds == 0.5 * 60:  # the wait between the two runs: the service stops and is started again
            local.stop()
            local.start()
        else:
            assert seconds < 10, "no other wait in this test is a long one"
            time.sleep(seconds)
    monkeypatch.setattr(live, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(live, "applicants", lambda: PEOPLE)
    monkeypatch.setattr(live, "ASLEEP", 0.5)  # a local service is back within seconds
    try:
        live.main([local.base, "--idle-minutes", "0.5", "--rate-limit", "30", "--rate-window", "3"], sleep=sleep)
    finally:
        local.stop()

    assert [path.name for path in tmp_path.iterdir()] == ["api_live_5_steps.md"]
    text = (tmp_path / "api_live_5_steps.md").read_text()
    assert [line for line in text.splitlines() if line.startswith("#")] == HEADINGS + [
        "## The same answers after the sleep", "## The rate limit"]
    assert f"Made by `python -m src.api_live {local.base}` on " in text and "up to 5 values per feature" in text
    assert "3 applicants were sent" in text and "left alone for 0.5 minutes" in text

    people, names = len(PEOPLE), len(MODEL_NAMES)
    assert cells(text, "## The round trip alone")[0][:2] == ["GET /health", str(2 * live.ROUND_TRIPS)]
    assert [row[:2] for row in cells(text, "## Time for one /score")] == [[label, str(2 * people)] for label in LABELS]
    assert sum(int(row[2]) for row in cells(text, "## Time for one /recourse")) == 2 * people * names
    waking = cells(text, "## Waking from sleep")
    assert waking[0][1:] == ["not known", "0.5"] and waking[2] == ["counted as waking from sleep (more than 0.5 seconds)", "no", "yes"]
    assert float(waking[1][2]) > 0.5 > float(waking[1][1]) and all(float(cell) >= 0 for row in waking[3:] for cell in row[1:])
    assert "Before the service's own answer `/health` gave: no connection (" in text  # nobody listened while it was away
    assert waits.count(30.0) == 1  # it had been away, so it was not left alone a second time

    # the same answers from the service that came back, as the contract promises for one running service
    for row in cells(text, "## The same answers after the sleep"):
        assert row[1] == row[2] == str(2 * people) and row[3] == row[4] == row[5] and int(row[3]) > 0
    assert "Every answer after the sleep was byte for byte the answer before it." in text

    # the real limit of 30 requests in 3 seconds was never run into and then found exactly where it is
    assert "During the two runs no request was answered with a 429 and no request was sent again" in text
    assert "30 requests were answered and the next one got a 429 that said to wait " in text
    assert " seconds. So the limit of 30 requests in 3 seconds held for this caller.\n" in text
    # and at that limit the service believed neither header
    assert text.endswith(live.claims_sentence(claimed()) + "\n\n" + ONE_ADDRESS + "\n")
    assert sum(waits) - 30 > 3  # which took waiting: for room under the limit and before trying it
    printed = capsys.readouterr().out
    assert "First run done" in printed and "Wrote reports/api_live_5_steps.md" in printed
    assert "So neither header let this caller pass as another one.\n\nWrote reports/" in printed


def stand_ins(monkeypatch, tmp_path, after: dict = SLEPT, steps: int = 51) -> dict:
    """main() with everything that takes time replaced, so only the wiring is left. Returns
    what each part was called with."""
    seen = {"sent": [], "checked": [], "firsts": [], "trips": 0, "order": []}
    monkeypatch.setattr(live, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(live, "wake", lambda base, sleep: seen["order"].append("wake") or seen.update(woken=base) or AWAKE)
    monkeypatch.setattr(live, "facts", lambda base: seen["order"].append("facts") or {"steps": steps})
    def did(what: str) -> None:
        seen["order"].append(what)
    monkeypatch.setattr(live, "first_requests",
                        lambda base, people, send: did("firsts") or seen["firsts"].append(send) or FIRSTS["before"])
    monkeypatch.setattr(live, "round_trips", lambda base, send: did("trips") or seen.update(trips=seen["trips"] + 1) or [0.2, 0.4])

    def send_all(base, people, run, send):  # one answer is another one the second time
        did("send")
        seen["sent"].append((base, len(people), run, send))
        raws = [changed()] * (len(TIMINGS) - 1) + [changed() if run == "before" else changed(estimated_default_risk=0.5)]
        return TIMINGS.assign(run=run, raw=raws)
    monkeypatch.setattr(live, "send_all", send_all)
    results = [CHECKED_BEFORE, CHECKED_AFTER]
    monkeypatch.setattr(live, "check_suggestions", lambda base, people, sent, send:
                        did("check") or seen["checked"].append(set(sent["run"])) or results.pop(0))
    monkeypatch.setattr(live, "rest", lambda base, minutes, sleep:
                        did("rest") or seen.update(rested=(base, minutes, sleep)) or after)
    monkeypatch.setattr(live, "try_the_limit", lambda base, person, limit, window, sleep:
                        did("try") or seen.update(tried=(base, person, limit, window, sleep)) or TRIED)
    return seen


def test_the_report_is_named_after_the_grid_the_service_uses(tmp_path, monkeypatch, capsys):
    seen = stand_ins(monkeypatch, tmp_path)
    live.main([BASE + "/"], sleep=no_sleep)  # a slash at the end of the address is dropped
    assert [path.name for path in (tmp_path / "reports").iterdir()] == ["api_live_51_steps.md"]
    text = (tmp_path / "reports" / "api_live_51_steps.md").read_text()
    assert f"Made by `python -m src.api_live {BASE}` on {time.strftime('%Y-%m-%d', time.gmtime())}, starting at " in text
    assert "up to 51 values per feature" in text and "left alone for 17 minutes" in text

    assert seen["woken"] == BASE and seen["trips"] == 2
    # a service that is asleep has to be woken before it is asked anything. After that the first
    # requests come before anything else, so that they are the first
    assert seen["order"] == ["wake", "facts", "firsts", "trips", "send", "check", "rest",
                             "firsts", "trips", "send", "check", "try"]
    assert [(base, people, run) for base, people, run, _ in seen["sent"]] == [(BASE, 24, "before"), (BASE, 24, "after")]
    assert seen["checked"] == [{"before"}, {"before"}]  # after the sleep the suggestions from before it are checked again
    sender = seen["sent"][0][3]
    assert isinstance(sender, live.Caller) and (sender.limit, sender.window, sender.sleep) == (30, 60.0, no_sleep)
    assert all(send is sender for send in [*seen["firsts"], seen["sent"][1][3]]) and len(seen["firsts"]) == 2
    assert seen["rested"] == (BASE, 17.0, no_sleep)
    assert seen["tried"] == (BASE, bench.applicants()[0], 30, 60.0, no_sleep)

    assert cells(text, "## The round trip alone") == [["GET /health", "4", "0.30", "0.40"]]  # the trips of both runs
    assert cells(text, "## Time for one /score")[0] == [LABELS[0], "6", "0.11", "0.30"]       # and the requests of both
    assert [row[1:] for row in cells(text, "## Waking from sleep")[3:]] == [["0.44", "0.44"], ["4.56", "4.56"]]
    assert "1 of the 18 answers changed across the sleep. In 1 only numbers changed, by 2.5e-01 at most." in text
    assert cells(text, "## The same answers after the sleep")[0][3:] == ["2", "2", "1"]
    assert "taken to be 30 requests in any 60 seconds" in text and "no request was answered with a 429" in text
    printed = capsys.readouterr().out
    assert "1 of the 18 answers changed across the sleep." in printed and "Wrote reports/api_live_51_steps.md" in printed
    assert "held for this caller" in printed and "Before the service's own answer" in printed
    assert printed.index(live.limit_sentence(TRIED, 30, 60.0)) < printed.index(live.claims_sentence(CLAIMED))


def test_the_report_gives_its_date_and_time_in_utc(tmp_path, monkeypatch):
    """An evening in New York is already the next day in UTC."""
    class Evening(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 9, 0, 30, tzinfo=tz) if tz else cls(2026, 12, 8, 19, 30)

    class Today(datetime.date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 8)
    stand_ins(monkeypatch, tmp_path)
    monkeypatch.setattr(live, "datetime", types.SimpleNamespace(datetime=Evening, date=Today, timezone=datetime.timezone,
                                                                 timedelta=datetime.timedelta))
    live.main([BASE], sleep=no_sleep)
    assert " on 2026-12-09, starting at 00:30 UTC. " in (tmp_path / "reports" / "api_live_51_steps.md").read_text()


def test_the_settings_given_on_the_command_line_are_the_ones_used(tmp_path, monkeypatch, capsys):
    seen = stand_ins(monkeypatch, tmp_path, after=STAYED_UP, steps=26)
    live.main(["http://127.0.0.1:8000", "--idle-minutes", "20", "--rate-limit", "10", "--rate-window", "30"], sleep=no_sleep)
    text = (tmp_path / "reports" / "api_live_26_steps.md").read_text()
    sender = seen["sent"][0][3]
    assert (sender.limit, sender.window) == (10, 30.0)
    assert seen["rested"] == ("http://127.0.0.1:8000", 20.0, no_sleep) and seen["tried"][2:4] == (10, 30.0)
    assert "taken to be 10 requests in any 30 seconds" in text and "## The same answers after the wait" in text
    assert "1 of the 18 answers changed across the wait." in text
    printed = capsys.readouterr().out
    assert "1 of the 18 answers changed across the wait." in printed and "**The service did not go to sleep.**" in printed


def test_the_callers_counts_reach_the_report(tmp_path, monkeypatch):
    stand_ins(monkeypatch, tmp_path)

    def send_all(base, people, run, send):
        send.refused, send.resent = send.refused + 2, send.resent + 1
        return TIMINGS.assign(run=run)
    monkeypatch.setattr(live, "send_all", send_all)
    live.main([BASE], sleep=no_sleep)
    assert ("During the two runs 4 requests were answered with a 429 and 2 requests were sent again"
            in (tmp_path / "reports" / "api_live_51_steps.md").read_text())


@pytest.mark.parametrize("arguments", [
    ["http://example.onrender.com"], ["example.onrender.com"], ["ftp://example.onrender.com"], [],
    [BASE, "--idle-minutes", "-1"], [BASE, "--rate-limit", "0"], [BASE, "--rate-window", "0"],
    [BASE, "--hold-minutes", "-1"], [BASE, "--limit-only", "--hold-minutes", "-0.5"]])
def test_an_address_or_a_setting_that_cannot_work_is_refused(tmp_path, monkeypatch, arguments, capsys):
    seen = stand_ins(monkeypatch, tmp_path)
    with pytest.raises(SystemExit) as stopped:
        live.main(arguments, sleep=no_sleep)
    assert stopped.value.code == 2 and "woken" not in seen and not (tmp_path / "reports").exists()
    if arguments and not arguments[0].startswith("https"):
        assert "the address has to start with https://" in capsys.readouterr().err


def test_a_local_address_is_allowed_without_https(tmp_path, monkeypatch):
    for address in ("http://127.0.0.1:8000", "http://localhost:10000"):
        seen = stand_ins(monkeypatch, tmp_path)
        live.main([address], sleep=no_sleep)
        assert seen["woken"] == address


def test_a_lost_connection_stops_the_measurement_and_writes_nothing(tmp_path, monkeypatch):
    stand_ins(monkeypatch, tmp_path)

    def gone(base):
        raise ConnectionResetError("reset by peer")
    monkeypatch.setattr(live, "facts", gone)
    with pytest.raises(SystemExit) as stopped:
        live.main([BASE], sleep=no_sleep)
    assert str(stopped.value) == f"The connection to {BASE} failed, so nothing was written (reset by peer)."
    assert not (tmp_path / "reports").exists()


def test_a_request_the_service_refuses_stops_the_measurement_and_writes_nothing(service, tmp_path, monkeypatch):
    monkeypatch.setattr(live, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(live, "applicants", lambda: [dict(PEOPLE[0], age=17)])
    with pytest.raises(SystemExit) as stopped:
        live.main([service.base, "--idle-minutes", "0"], sleep=no_sleep)
    assert f"{service.base}/score answered 422, so the measurement stopped and nothing was written" in str(stopped.value)
    assert list(tmp_path.iterdir()) == []


def test_a_service_that_stays_awake_is_reported_as_such(service, tmp_path, monkeypatch):
    """The real service again, left alone for no time at all. The limit it is given is far more
    than the script sends, so trying the limit is left to the tests above."""
    monkeypatch.setattr(live, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(live, "applicants", lambda: PEOPLE[:1])
    monkeypatch.setattr(live, "try_the_limit", lambda base, person, limit, window, sleep: dict(TRIED, answered=100_000))
    live.main([service.base, "--idle-minutes", "0", "--rate-limit", "100000"], sleep=no_sleep)
    text = (tmp_path / "api_live_5_steps.md").read_text()
    assert "## The same answers after the wait" in text and "**The service did not go to sleep.**" in text
    assert "After the first 0 minutes the service was still awake, so it was left alone for 0 more." in text
    assert cells(text, "## Waking from sleep")[2][1:] == ["no", "no"]
    assert "Every answer after the wait was byte for byte the answer before it." in text
    assert all(row[1] == row[2] == "2" for row in cells(text, "## The same answers after the wait"))
    assert {row[1] for row in cells(text, "## Time for one /recourse")} <= {APPROVED, SUGGESTIONS, NONE}


# ---------------------------------------------------------------------------
# The rate limit alone
# ---------------------------------------------------------------------------

def test_limit_only_tries_the_limit_and_nothing_else(tmp_path, monkeypatch):
    seen = stand_ins(monkeypatch, tmp_path)
    monkeypatch.setattr(live, "limit_alone", lambda *given: seen["order"].append("limit") or seen.update(limit=given))
    live.main([BASE, "--limit-only"], sleep=no_sleep)
    # the service is woken and has to be this repo's. Then the limit is tried and that is all
    assert seen["order"] == ["wake", "facts", "limit"] and not (tmp_path / "reports").exists()
    assert seen["limit"] == (BASE, bench.applicants()[0], 30, 60.0, 5.0, no_sleep) and live.HOLD_MINUTES == 5.0

    live.main([BASE, "--limit-only", "--rate-limit", "10", "--rate-window", "30", "--hold-minutes", "0"], sleep=no_sleep)
    assert seen["limit"][2:5] == (10, 30.0, 0.0)

    seen = stand_ins(monkeypatch, tmp_path)  # without --limit-only the whole measurement runs and holds nothing
    monkeypatch.setattr(live, "hold_the_limit", lambda *given: 1 / 0)
    live.main([BASE, "--hold-minutes", "3"], sleep=no_sleep)
    assert seen["order"][-1] == "try" and (tmp_path / "reports" / "api_live_51_steps.md").exists()


def alone(monkeypatch, capsys, found: dict | None, minutes: float = 5.0) -> tuple:
    """limit_alone() with a try that found this and a hold that takes no time. Returns what was
    printed and what the try and the hold were called with."""
    called = {}
    monkeypatch.setattr(live, "try_the_limit", lambda *given: called.update(tried=given) or dict(TRIED, claimed=found))
    monkeypatch.setattr(live, "hold_the_limit", lambda *given: called.update(held=given)
                        or {"seconds": 300.2, "refused": 290, "scored": 150, "lost": None})
    live.limit_alone(BASE, PEOPLE[0], 30, 60.0, minutes, no_sleep)
    return capsys.readouterr().out, called


def test_the_limit_alone_holds_this_machine_at_it_for_a_second_address(monkeypatch, capsys):
    printed, called = alone(monkeypatch, capsys, CLAIMED)
    assert called == {"tried": (BASE, PEOPLE[0], 30, 60.0, no_sleep), "held": (BASE, PEOPLE[0], 30, 5.0, no_sleep)}
    lines = printed.splitlines()
    assert lines[0] == ("Sending nothing for 60 seconds, so that no earlier request still counts. Then /score requests in a "
                        "row until one is refused")
    assert lines[1:4] == ["", live.limit_sentence(TRIED, 30, 60.0), live.claims_sentence(CLAIMED)]
    assert lines[4] == "" and lines[5].startswith("This machine is at the limit now and is kept there for 5 minutes, until about ")
    until = datetime.datetime.strptime(lines[5].rsplit(" ", 1)[1], "%H:%M:%S.")  # a time of day, five minutes from now
    now = datetime.datetime.now()
    assert 290 <= ((until.hour * 60 + until.minute) * 60 + until.second - (now.hour * 60 + now.minute) * 60 - now.second) % 86400 <= 301
    assert lines[6:9] == ["Send one /score request from a second address meanwhile, such as a phone on mobile data with Wi-Fi off:",
                          f"open {BASE}/docs, then POST /score, Try it out and Execute.",
                          "It should get a 200 while this machine keeps getting a 429. Ctrl+C ends the wait early."]
    assert lines[9:] == ["", live.hold_sentence({"seconds": 300.2, "refused": 290, "scored": 150, "lost": None}), "",
                         "No report was written"]


@pytest.mark.parametrize("found", [None, claimed(xff=(SCORED, 200)), claimed(cf=(UNCLEAR, None)), claimed(after=(SCORED, 200))],
                         ids=["the limit did not hold", "a claim was scored", "a claim was unclear", "no longer refused"])
def test_no_second_address_is_tried_unless_the_limit_counts_this_caller_alone(monkeypatch, capsys, found):
    printed, called = alone(monkeypatch, capsys, found)
    assert "held" not in called and "is kept there" not in printed
    assert printed.endswith(live.claims_sentence(found) + "\n\nThat does not show a limit that counts each caller alone, so "
                            "this machine was not kept at the limit for a second address to be tried.\n\nNo report was written\n")


def test_the_limit_alone_without_a_hold(monkeypatch, capsys):
    for found in (CLAIMED, None):
        printed, called = alone(monkeypatch, capsys, found, minutes=0)
        assert "held" not in called and printed.endswith(live.claims_sentence(found) + "\n\nNo report was written\n")


def test_the_limit_alone_on_a_real_service(tmp_path, monkeypatch, capsys):
    local = Local(SEARCH_STEPS=5, RATE_LIMIT=5, RATE_WINDOW=2, **NOBODY)
    monkeypatch.setattr(live, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(live, "BEAT", 0.2)
    try:
        live.main([local.base, "--limit-only", "--rate-limit", "5", "--rate-window", "2", "--hold-minutes", "0.05"])
    finally:
        local.stop()
    printed = capsys.readouterr().out
    assert "It searches with up to 5 values per feature\nSending nothing for 2 seconds" in printed
    assert ("5 requests were answered and the next one got a 429 that said to wait 2 seconds. So the limit of 5 requests "
            "in 2 seconds held for this caller.\n" + live.claims_sentence(claimed()) + "\n") in printed
    assert "is kept there for 0.05 minutes, until about " in printed and f"open {local.base}/docs, then POST /score" in printed
    kept = printed.split("This machine was kept at the limit for 0.1 minutes: ")[1]  # three seconds of it
    refused, scored = (int(part.split()[0]) for part in kept.split(".")[0].split(" refused and "))
    assert refused >= 5 and 5 <= scored <= 15  # the room of the first five opened at least once
    assert printed.endswith("refused again.\n\nNo report was written\n") and list(tmp_path.iterdir()) == []
