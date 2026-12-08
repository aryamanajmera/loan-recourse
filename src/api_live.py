"""Time the API where it is deployed.

src/api_benchmark.py times the service in a container on the machine that runs the script.
This one asks the deployed service, which is a free web service on Render. It measures what a
caller on the internet gets: how long /score and /recourse take under each model, how long
the service takes to answer after Render has put it to sleep and whether it then gives the
same answers as before. It writes reports/api_live_N_steps.md, where N is the grid size the
service says it searches with.

The requests are the benchmark's: the app's four examples and twenty made up applicants under
each model, one request at a time. The script keeps under the service's rate limit, so part of
its time goes on waiting. Between its two runs it leaves the service alone for 17 minutes,
because Render puts a free service to sleep after 15 minutes without a request.

At the end it tries the rate limit: whether the service refuses a caller after exactly as many
requests as its limit allows and whether that caller can then pass as another one by writing
a made up address into a header.

Run from the project root with the address of the service:
  python -m src.api_live https://loan-recourse-api.onrender.com

The full run took about 38 minutes on my M3 Mac, most of it waiting.

With --limit-only it tries the rate limit alone and writes no report. It then keeps this
machine at the limit for five minutes, so that a request sent from a second address meanwhile
shows whether the limit counts each caller alone:
  python -m src.api_live https://loan-recourse-api.onrender.com --limit-only
"""
import argparse
import datetime
import http.client
import json
import re
import ssl
import time
import urllib.error
import urllib.request
from collections import Counter, deque

import pandas as pd

from .api_benchmark import (FIRST, REQUEST_TIMEOUT, applicants, check_suggestions, compare, first_requests, pace_table,
                            recourse_table, restart_table, score_table, send_all, timing, what_differed)
from .config import MODEL_NAMES, REPORTS_DIR
from .search_audit import markdown
from .shared import load_meta

LIMIT, WINDOW = 30, 60.0            # the service's RATE_LIMIT and RATE_WINDOW unless it was given others
LIMITED = ("/score", "/recourse")   # the paths the service's rate limit counts
IDLE_MINUTES = 17.0                 # Render puts a free service to sleep after 15 minutes without a request
ASLEEP = 5.0                        # a first answer that takes more than this many seconds counts as waking from sleep
RESTS = 2                           # times the service is left alone before giving up on it going to sleep
WAKE_TIMEOUT = 300                  # seconds to wait for a sleeping service to answer
ROUND_TRIPS = 20                    # requests to /health at the start of each run
TRIES = 3                           # times one request is sent before giving up on it
PAUSE = 5.0                         # seconds before a request is sent again
REFUSALS = 10                       # times one request may be answered with 429 before giving up on it
EXTRA = 10                          # requests past the limit that try_the_limit() sends before it stops
GATEWAY = (502, 503, 504)           # answers from the proxies in front of the service, not from the service
MADE_UP = "203.0.113.7"             # an address no caller has. Its range is set aside for examples
CLAIMS = ("CF-Connecting-IP", "X-Forwarded-For")  # headers a caller could write another address into
HOLD_MINUTES = 5.0                  # minutes --limit-only keeps this machine at the limit
BEAT = 1.0                          # seconds between two tries while the limit is held
TELL = 30.0                         # seconds between two lines of progress while the limit is held

# What one /score request got
SCORED = "scored"                   # the service's score
REFUSED = "refused"                 # the service's own refusal for too many requests
TURNED_AWAY = "turned away"         # any other status from 400 to 499, which a proxy can send for the service
UNCLEAR = "unclear"                 # anything else, such as a failed connection or a proxy's 502

OPEN = urllib.request.build_opener()  # through this machine's proxy if it has one
HEADERS = {"Content-Type": "application/json", "User-Agent": "loan-recourse-api-live"}
FAILED = (OSError, http.client.HTTPException)  # what a request raises when the connection fails


# ---------------------------------------------------------------------------
# Requests to a service on the internet
# ---------------------------------------------------------------------------

def ask(base: str, path: str, body: dict | None = None, timeout: float = REQUEST_TIMEOUT,
        headers: dict | None = None) -> tuple:
    """One request to the service at `base`, with `headers` on top of the usual ones. Returns the
    status, the body exactly as it arrived, the seconds from sending the request to holding the
    whole answer and the seconds a Retry-After header says to wait, None without one."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + path, data=data, headers={**HEADERS, **(headers or {})})
    started = time.perf_counter()
    try:
        with OPEN.open(request, timeout=timeout) as response:
            status, raw, wait = response.status, response.read(), response.headers.get("Retry-After")
    except urllib.error.HTTPError as refused:
        status, raw, wait = refused.code, refused.read(), refused.headers.get("Retry-After")
    return status, raw, time.perf_counter() - started, float(wait) if wait and wait.isdigit() else None


def is_up(status: int, raw: bytes) -> bool:
    """Whether an answer from /health is the service's own. A proxy in front of a sleeping
    service can answer in its place."""
    try:
        return status == 200 and json.loads(raw) == {"status": "ok"}
    except ValueError:
        return False


def unchecked(lost: BaseException) -> bool:
    """Whether a request failed because the service's certificate could not be verified. urllib
    wraps that error in one of its own."""
    return any(isinstance(error, ssl.SSLCertVerificationError) for error in (lost, getattr(lost, "reason", None)))


def wake(base: str, sleep=time.sleep) -> dict:
    """Ask /health until the service itself answers. Returns the seconds from the first request
    to that answer and what came back before it: a status, or that there was no connection.
    A certificate that cannot be verified stops it at once, because waiting does not change that."""
    began, seen = time.perf_counter(), []
    while True:
        try:
            status, raw, _, _ = ask(base, "/health", timeout=WAKE_TIMEOUT)
            if is_up(status, raw):
                return {"seconds": time.perf_counter() - began, "seen": seen}
            seen.append("a page in place of the answer" if status == 200 else str(status))
        except FAILED as lost:
            if unchecked(lost):
                raise SystemExit(f"Python could not verify the certificate of {base}, so nothing was asked and nothing "
                                 f"was written:\n{lost}\nA Python with no root certificates fails this way for every "
                                 "address. The environment variable SSL_CERT_FILE can name a file of them.")
            seen.append("no connection")
        if time.perf_counter() - began > WAKE_TIMEOUT:
            raise SystemExit(f"{base}/health did not give the service's own answer within {WAKE_TIMEOUT} seconds. "
                             f"The last tries gave: {', '.join(seen[-5:])}")
        sleep(1)


class Caller:
    """Sends a request the way api_benchmark.answered() does and returns the same, for a service
    on the internet. It keeps under the service's rate limit, waits when the service answers 429
    and sends a request again when the connection fails or a proxy answers for the service."""

    def __init__(self, limit: int = LIMIT, window: float = WINDOW, clock=time.monotonic, sleep=time.sleep):
        self.limit, self.window, self.clock, self.sleep = limit, window, clock, sleep
        self.times = deque()  # when the answers to this caller's last requests to the limited paths arrived
        self.refused = 0      # answers of 429
        self.resent = 0       # requests sent again after a failed connection or a proxy's answer

    def wait_for_room(self) -> None:
        """Wait until fewer than `limit` requests were answered in the last `window` seconds. The
        service counts a request when it arrives, which is before its answer comes back. So going
        by the answers never sends the service more than it lets through."""
        while True:
            now = self.clock()
            while self.times and self.times[0] <= now - self.window:
                self.times.popleft()
            if len(self.times) < self.limit:
                return
            self.sleep(self.times[0] + self.window - now + 0.01)  # a touch more, so rounding cannot leave it short

    def __call__(self, base: str, path: str, body: dict | None = None) -> tuple:
        """The answer to a request that has to succeed and the seconds it took. Time spent
        waiting is not part of those seconds and neither is a try that failed."""
        failed = refused = 0
        while True:
            if path in LIMITED:
                self.wait_for_room()
            try:
                status, raw, seconds, wait = ask(base, path, body)
            except FAILED as lost:
                status, raw, wait = None, str(lost).encode(), None
            if path in LIMITED:
                self.times.append(self.clock())
            if status == 200:
                return raw, seconds
            if status == 429 and refused < REFUSALS:
                refused, self.refused = refused + 1, self.refused + 1
                self.sleep(self.window if wait is None else wait)
            elif (status is None or status in GATEWAY) and failed < TRIES - 1:
                failed, self.resent = failed + 1, self.resent + 1
                self.sleep(PAUSE)
                wake(base, self.sleep)
            else:
                what = "could not be reached" if status is None else f"answered {status}"
                raise SystemExit(f"{base}{path} {what}, so the measurement stopped and nothing was written:\n"
                                 f"{raw.decode(errors='replace')[:500]}")


def facts(base: str) -> dict:
    """What the service says about itself: the size of its search grid, which its docs page
    prints. Stops unless the service has this repo's four models with their cutoffs, because
    the report would otherwise describe some other service."""
    def read(path: str):
        status, raw, _, _ = ask(base, path)
        try:
            return json.loads(raw) if status == 200 else None
        except ValueError:
            return None
    meta = load_meta()
    mine = [(name, float(meta["thresholds"][name])) for name in MODEL_NAMES]
    try:
        theirs = [(model["name"], model["approval_cutoff"]) for model in read("/models")["models"]]
        grid = re.search(r"has up to (\d+) values", read("/openapi.json")["info"]["description"])
    except (KeyError, TypeError):
        theirs, grid = None, None
    if theirs != mine or grid is None:
        raise SystemExit(f"The service at {base} does not have this repo's four models with their cutoffs, "
                         "so its answers would not be this repo's. Nothing was measured.")
    return {"steps": int(grid.group(1))}


def round_trips(base: str, send, n: int = ROUND_TRIPS) -> list:
    """The seconds of `n` requests to /health, one after another. /health scores nothing, so
    this is the network, the connection and whatever stands in front of the service."""
    return [send(base, "/health")[1] for _ in range(n)]


def asleep(woke: dict) -> bool:
    """Whether the service had been asleep, going by how long its first answer took."""
    return woke["seconds"] > ASLEEP


def rest(base: str, minutes: float, sleep=time.sleep) -> dict:
    """Leave the service alone for `minutes`, then wake it. A service that answers at once had
    not gone to sleep. The request that showed it started its 15 minutes again, so the service
    is left alone for another `minutes`, once. Returns what wake() returned, the minutes and
    how many times the service was left alone."""
    for rests in range(1, RESTS + 1):
        back = datetime.datetime.now() + datetime.timedelta(minutes=minutes)
        print(f"Leaving the service alone for {minutes:g} minutes so that Render puts it to sleep. "
              f"The next request goes out at about {back:%H:%M}", flush=True)
        sleep(minutes * 60)
        woke = wake(base, sleep)
        if asleep(woke):
            break
        print(f"The service answered in {woke['seconds']:.1f} seconds, so it had not gone to sleep", flush=True)
    return {**woke, "minutes": minutes, "rests": rests}


def got(status: int | None, raw: bytes = b"", wait: float | None = None) -> str:
    """What one /score request got: SCORED, REFUSED, TURNED_AWAY or UNCLEAR. The service's own
    refusal is a 429 that says how long to wait and carries the service's list of errors. A proxy
    in front of the service can send a 429 of its own, which counts as TURNED_AWAY."""
    try:
        answer = json.loads(raw)
    except ValueError:
        answer = None
    if status == 200:
        return SCORED if isinstance(answer, dict) and "estimated_default_risk" in answer else UNCLEAR
    if status == 429 and wait is not None and isinstance(answer, dict) and isinstance(answer.get("errors"), list):
        return REFUSED
    return TURNED_AWAY if status is not None and 400 <= status < 500 else UNCLEAR


def ask_for_a_score(base: str, body: dict, headers: dict | None = None) -> tuple:
    """One /score request: what it got in got()'s words and its status, which is None for a failed connection."""
    try:
        status, raw, _, wait = ask(base, "/score", body, headers=headers)
    except FAILED:
        return UNCLEAR, None
    return got(status, raw, wait), status


def claim_another_address(base: str, body: dict) -> dict:
    """For a caller the service has just refused at its limit: ask again while claiming to come
    from MADE_UP, once in each of the CLAIMS headers. Then ask once more with none of them.
    Returns what each request got. A claim that is scored got this caller past the limit. The
    last request shows whether the caller was still at its limit when the claims had been sent."""
    claims = {header: ask_for_a_score(base, body, {header: MADE_UP}) for header in CLAIMS}
    return {"claims": claims, "after": ask_for_a_score(base, body)}


def held(tried: dict, limit: int) -> bool:
    """Whether the limit held for this caller alone: exactly `limit` requests were answered and
    the service itself refused the next one."""
    return tried["answered"] == limit and tried["own"]


def try_the_limit(base: str, person: dict, limit: int, window: float, sleep=time.sleep) -> dict:
    """Send /score requests in a row until the service refuses one, `limit + EXTRA` at most.
    Before that nothing is sent for `window` seconds, so that no earlier request still counts.
    Returns how many were answered, the status that ended it (200 when none was refused and
    None when the connection failed), whether that was the service's own refusal, the seconds
    a 429 said to wait and the seconds it all took. When the limit held, the caller is at its
    limit, so `claimed` is what claim_another_address() then found. Otherwise it is None."""
    sleep(window)
    body = dict(model=next(iter(MODEL_NAMES)), **person)
    answered, status, raw, wait, began = 0, 200, b"", None, time.perf_counter()
    try:
        while answered < limit + EXTRA:
            status, raw, _, wait = ask(base, "/score", body)
            if status != 200:
                break
            answered += 1
    except FAILED:
        status = None
    tried = {"answered": answered, "status": status, "own": got(status, raw, wait) == REFUSED,
             "retry_after": wait if status == 429 else None, "seconds": time.perf_counter() - began}
    return {**tried, "claimed": claim_another_address(base, body) if held(tried, limit) else None}


def could_not_choose(claimed: dict | None) -> bool:
    """Whether the claims showed that a caller cannot pass as another address: none was scored,
    none was unclear and the caller was still refused afterwards."""
    return (claimed is not None and claimed["after"][0] == REFUSED
            and all(what in (REFUSED, TURNED_AWAY) for what, _ in claimed["claims"].values()))


def hold_the_limit(base: str, person: dict, limit: int, minutes: float, sleep=time.sleep, clock=time.monotonic) -> dict:
    """Keep a caller that is at its limit there for `minutes`, so that a request from a second
    address can be tried meanwhile. Every BEAT seconds it sends /score requests until the service
    refuses one. A request the service scores has used room that had just opened in the window,
    so each round ends with this caller back at its limit. The service counts only the requests
    it lets through, so the refused ones cost it next to nothing.

    Returns the seconds it held, how many requests were refused and how many scored and, when a
    round did not end in the service's own refusal, what its last request got. Ctrl+C ends it early."""
    body = dict(model=next(iter(MODEL_NAMES)), **person)
    began = told = clock()
    refused = scored = 0
    lost = None
    try:
        while clock() - began < minutes * 60:
            for _ in range(limit + EXTRA):
                what, status = ask_for_a_score(base, body)
                if what != SCORED:
                    break
                scored += 1
            if what != REFUSED:
                lost = (what, status)
                break
            refused += 1
            if clock() - told >= TELL:
                told = clock()
                print(f"{datetime.datetime.now():%H:%M:%S}  still at the limit, {refused} requests refused so far", flush=True)
            sleep(BEAT)
    except KeyboardInterrupt:
        pass
    return {"seconds": clock() - began, "refused": refused, "scored": scored, "lost": lost}


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

def trip_table(trips: list) -> pd.DataFrame:
    return pd.DataFrame([{"request": "GET /health", **timing(pd.Series(trips))}])


def wake_table(woke: dict, firsts: dict) -> pd.DataFrame:
    """`woke` holds what wake() returned at first contact and what rest() returned after the
    wait. `firsts` holds the first requests after each."""
    label = MODEL_NAMES[FIRST]
    rows = [("minutes the service was left alone before it", "not known", f"{woke['after']['minutes']:g}"),
            ("seconds until /health answered", *(f"{woke[run]['seconds']:.2f}" for run in ("before", "after"))),
            (f"counted as waking from sleep (more than {ASLEEP:g} seconds)",
             *("yes" if asleep(woke[run]) else "no" for run in ("before", "after"))),
            (f"seconds for the first /score, under {label}", *(f"{firsts[run]['/score']:.2f}" for run in ("before", "after"))),
            (f"seconds for the first /recourse, under {label}",
             *(f"{firsts[run]['/recourse']:.2f}" for run in ("before", "after")))]
    return pd.DataFrame(rows, columns=["measure", "first contact", "after being left alone"])


def while_waking(woke: dict) -> str:
    """What a caller got from /health while the service woke, in a sentence."""
    if not woke["seen"]:
        return "The request that woke the service was held until the service could answer it. Nothing else came back first."
    seen = ", ".join(f"{what} ({'once' if times == 1 else f'{times} times'})" for what, times in Counter(woke["seen"]).items())
    return f"Before the service's own answer `/health` gave: {seen}."


def waking_notes(woke: dict) -> str:
    """What the table on waking cannot say: a second wait and what came back while the service
    woke, or that it never went to sleep."""
    after, notes = woke["after"], []
    if after["rests"] > 1:
        notes.append(f"After the first {after['minutes']:g} minutes the service was still awake, so it was left alone "
                     f"for {after['minutes']:g} more.")
    if asleep(after):
        notes.append(while_waking(after))
    else:
        notes.append(f"**The service did not go to sleep.** After {after['minutes']:g} minutes without a request it "
                     "still answered at once, so no wake from sleep was timed after the wait.")
    return " ".join(notes)


def were(count: int, thing: str) -> str:
    """'no request was', '1 request was' or '3 requests were'."""
    return f"{count} {thing}s were" if count > 1 else f"{'1' if count else 'no'} {thing} was"


def limit_sentence(tried: dict, limit: int, window: float) -> str:
    """What try_the_limit() found, in a sentence or two."""
    answered, status = tried["answered"], tried["status"]
    if status == 429 and tried["own"]:
        said = "" if tried["retry_after"] is None else f" that said to wait {tried['retry_after']:.0f} seconds"
        found = (f"{were(answered, 'request')} answered and the next one got a 429{said}." if answered
                 else f"The first request already got a 429{said}.")
        if answered == limit:
            return f"{found} So the limit of {limit} requests in {window:g} seconds held for this caller."
        if answered < limit:
            return (f"{found} That is fewer than the {limit} the limit allows one caller. Either the service counted "
                    "requests from elsewhere together with these or its limit is set lower.")
        return (f"{found} That is more than the {limit} the limit allows one caller. Either the service's limit is "
                "set higher or it did not count all of these as one caller's.")
    if status == 200 and tried["seconds"] > window:
        return (f"All {answered} were answered, but sending them took {tried['seconds']:.0f} seconds. That is longer "
                f"than the {window:g} seconds the limit looks back, so this says nothing about the limit.")
    if status == 200:
        return (f"All {answered} were answered within {tried['seconds']:.0f} seconds and none was refused. Either the "
                f"service's limit is set higher than {limit} or it does not count these requests as one caller's.")
    why = "the connection failed" if status is None else f"`/score` answered {status}"
    if status == 429:
        why += " and that was not the service's own refusal"
    return f"The check stopped after {answered} answers, because {why}. It says nothing about the limit."


def came_back(what: str, status: int | None) -> str:
    """What one /score request got, as the end of a sentence."""
    if what == SCORED:
        return "was scored"
    if what == REFUSED:
        return "was refused by the service with a 429 of its own"
    if what == TURNED_AWAY:
        return f"got a {status} and no score"
    return "got no answer" if status is None else f"got a {status} that was neither a score nor a refusal"


def claims_sentence(claimed: dict | None) -> str:
    """What claim_another_address() found, in a few sentences."""
    if claimed is None:
        return ("No request that claims another address was sent, because the service had not refused this caller "
                "at exactly its limit.")
    parts = [f"The request with `{header}` {came_back(what, status)}." for header, (what, status) in claimed["claims"].items()]
    scored = [f"`{header}`" for header, (what, _) in claimed["claims"].items() if what == SCORED]
    if claimed["after"][0] != REFUSED:
        parts.append(f"After them the request with neither header {came_back(*claimed['after'])}, so this caller was no "
                     "longer at its limit and these requests show nothing.")
        return " ".join(parts)
    parts.append("After them the request with neither header was still refused.")
    if scored:
        parts.append(f"**So a caller at its limit can get past it by writing another address into {' or '.join(scored)}.**")
    elif could_not_choose(claimed):
        parts.append("So neither header let this caller pass as another one.")
    else:
        parts.append("That leaves open whether a caller can pass as another one.")
    return " ".join(parts)


def hold_sentence(hold: dict) -> str:
    """What hold_the_limit() did, in a sentence or two."""
    counts = f"{were(hold['refused'], 'request')} refused and {were(hold['scored'], 'request')} scored"
    if hold["lost"] is None:
        return (f"This machine was kept at the limit for {hold['seconds'] / 60:.1f} minutes: {counts}. Each one that "
                "was scored had used room that had just opened and the request after it was refused again.")
    return (f"After {hold['seconds']:.0f} seconds a request {came_back(*hold['lost'])} where the service's own refusal "
            f"was expected, so this machine was no longer kept at the limit. Until then {counts}.")


def report(requests: pd.DataFrame, trips: list, woke: dict, firsts: dict, compared: pd.DataFrame,
           checked_before: pd.DataFrame, checked_after: pd.DataFrame, tried: dict, facts: dict) -> str:
    """reports/api_live_N_steps.md as text. `requests` holds both runs."""
    people = requests["applicant"].nunique()
    slept = asleep(woke["after"])
    event = "the sleep" if slept else "the wait"
    limit, window = facts["limit"], facts["window"]
    if slept:
        then = "A request woke it and every request was sent a second time."
        compared_how = ("Every request of the first run was sent again after the service woke and the two answers "
                        "were compared byte for byte.")
    else:
        then = "It did not go to sleep. Every request was sent a second time all the same."
        compared_how = ("The service did not go to sleep, so this compares two runs on the same running service. "
                        "Every request of the first run was sent again and the two answers were compared byte for byte.")
    return "\n\n".join([
        "# API benchmark on the live service",

        f"What a caller on the internet gets from the API where it is deployed: {facts['base']}, a free web "
        f"service on Render. {people} applicants were sent to `/score` and `/recourse` under each of the four "
        f"models, one request at a time. Then the service was left alone for {woke['after']['minutes']:g} minutes, "
        f"because Render puts a free service to sleep after 15 minutes without a request. {then} The applicants "
        "are the app's examples and made up ones. None is a row from the dataset.",

        f"Made by `python -m src.api_live {facts['base']}` on {facts['date']}, starting at {facts['time']} UTC. "
        f"The service's docs page said its search uses up to {facts['steps']} values per feature. Its four models "
        "and their cutoffs are the ones in this repo.",

        "Read every number here with these limits in mind:\n"
        "- Every time includes the network between the machine that sent the requests and the service. Each "
        "request opened a connection of its own. The first table shows what that costs when the service does no "
        "work.\n"
        "- This is one caller on one day, sending one request at a time. A free service shares its hardware, so "
        "the same request can take longer at another hour.\n"
        "- The applicants are made up. How long a search takes depends on the applicant, so real applicants "
        "would give other medians.\n"
        f"- The requests were kept under the service's rate limit, taken to be {limit} requests in any "
        f"{window:g} seconds. The time spent waiting for that is in none of the tables.\n"
        "- Memory was not measured, because a free service gives no way to read it. `reports/api_benchmark.md` "
        "has it for the same image in a container with the same limits.\n"
        "- Whether the service woke up on the same hardware it went to sleep on is not known.",

        "## The round trip alone",
        "Seconds for one request to `/health`, which scores nothing: the network, the connection and whatever "
        "stands in front of the service. Sent at the start of each run.",
        markdown(trip_table(trips)),

        "## Time for one /score",
        "Seconds from sending a request to holding the whole answer, over both runs.",
        markdown(score_table(requests)),

        "## Time for one /recourse",
        "An approved applicant is not searched for. A declined applicant is. Its answer either holds "
        "suggestions or says there are none. Under XGBoost with monotonic rules the search can stop after one "
        "check when even the best case misses the safety margin.",
        markdown(recourse_table(requests)),

        "## How many searches fit in a minute",
        "The service runs one search at a time. The last column is 60 seconds over the median time for a "
        "declined applicant, rounded down: what one caller can get answered in a minute when every request is a "
        "declined applicant under that model. The rate limit can allow fewer.",
        markdown(pace_table(requests)),

        "## Waking from sleep",
        "Render starts a sleeping service again when a request arrives. The script asks `/health` until the "
        f"service itself answers and counts a wait of more than {ASLEEP:g} seconds as waking from sleep. At first "
        "contact nothing is known about how long the service had been left alone. The last two rows are the first "
        "requests after that answer. The tables above leave them out.",
        markdown(wake_table(woke, firsts)),
        waking_notes(woke),

        f"## The same answers after {event}",
        f"{compared_how} Each suggestion returned before {event} was also sent to `/score` with its changes made, "
        f"once before {event} and once after it. Each time the risk was compared with the one the suggestion showed.",
        markdown(restart_table(compared, checked_before, checked_after, event)),
        what_differed(compared, event),

        "## The rate limit",
        f"During the two runs {were(facts['refused'], 'request')} answered with a 429 and "
        f"{were(facts['resent'], 'request')} sent again after the connection failed or a proxy answered in place of "
        f"the service. At the end the script sent nothing for {window:g} seconds and then sent `/score` requests in a "
        f"row until one was refused, {limit + EXTRA} at most.",
        limit_sentence(tried, limit, window),

        "A caller who could pass as another address would get around the limit. So right after a refusal at "
        f"exactly the limit the script sends two more `/score` requests that each claim to come from {MADE_UP}, an "
        f"address from a range set aside for examples: one in the `{CLAIMS[0]}` header and one in the `{CLAIMS[1]}` "
        "header. Then it sends one more request with neither header.",
        claims_sentence(tried["claimed"]),

        "The automated run tested one address. What a second address gets while this one is refused cannot be seen "
        "from one machine and has to be checked separately.",
    ]) + "\n"


def limit_alone(base: str, person: dict, limit: int, window: float, minutes: float, sleep=time.sleep) -> None:
    """What --limit-only does: try the limit and, when it counts this caller alone, keep this
    machine at it for `minutes` so that a second address can be tried by hand meanwhile. It
    prints what it found and writes nothing."""
    print(f"Sending nothing for {window:g} seconds, so that no earlier request still counts. Then /score requests in a "
          "row until one is refused", flush=True)
    tried = try_the_limit(base, person, limit, window, sleep)
    print("\n" + limit_sentence(tried, limit, window))
    print(claims_sentence(tried["claimed"]))
    if could_not_choose(tried["claimed"]) and minutes > 0:
        until = datetime.datetime.now() + datetime.timedelta(minutes=minutes)
        print(f"\nThis machine is at the limit now and is kept there for {minutes:g} minutes, until about {until:%H:%M:%S}.\n"
              "Send one /score request from a second address meanwhile, such as a phone on mobile data with Wi-Fi off:\n"
              f"open {base}/docs, then POST /score, Try it out and Execute.\n"
              "It should get a 200 while this machine keeps getting a 429. Ctrl+C ends the wait early.\n", flush=True)
        print(hold_sentence(hold_the_limit(base, person, limit, minutes, sleep)))
    elif minutes > 0:
        print("\nThat does not show a limit that counts each caller alone, so this machine was not kept at the limit "
              "for a second address to be tried.")
    print("\nNo report was written")


def main(arguments: list | None = None, sleep=time.sleep) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url", help="where the service answers, such as https://loan-recourse-api.onrender.com")
    parser.add_argument("--idle-minutes", type=float, default=IDLE_MINUTES,
                        help="minutes to leave the service alone between the two runs, so that it goes to sleep")
    parser.add_argument("--rate-limit", type=int, default=LIMIT, help="what the service's RATE_LIMIT is set to")
    parser.add_argument("--rate-window", type=float, default=WINDOW, help="what the service's RATE_WINDOW is set to")
    parser.add_argument("--limit-only", action="store_true", help="try the rate limit and nothing else. Writes no report")
    parser.add_argument("--hold-minutes", type=float, default=HOLD_MINUTES,
                        help="with --limit-only: minutes to keep this machine at the limit, so that a second address "
                             "can be tried meanwhile. 0 for none")
    args = parser.parse_args(arguments)
    base = args.url.rstrip("/")
    if not base.startswith(("https://", "http://127.0.0.1:", "http://localhost:")):
        parser.error("the address has to start with https://")
    if args.idle_minutes < 0 or args.hold_minutes < 0 or args.rate_limit < 1 or not args.rate_window > 0:
        parser.error("--idle-minutes and --hold-minutes cannot be negative, --rate-limit has to be 1 or more and "
                     "--rate-window above 0")
    began, now = time.time(), datetime.datetime.now(datetime.timezone.utc)

    people = applicants()
    send = Caller(args.rate_limit, args.rate_window, sleep=sleep)
    woke, firsts = {}, {}
    try:
        woke["before"] = wake(base, sleep)
        about = facts(base)
        print(f"The service answered after {woke['before']['seconds']:.1f} seconds. "
              f"It searches with up to {about['steps']} values per feature", flush=True)
        if args.limit_only:
            limit_alone(base, people[0], args.rate_limit, args.rate_window, args.hold_minutes, sleep)
            return
        firsts["before"] = first_requests(base, people, send)
        trips = round_trips(base, send)
        before = send_all(base, people, "before", send)
        checked_before = check_suggestions(base, people, before, send)
        for table in (score_table(before), recourse_table(before)):
            print("\n" + table.to_string(index=False))
        print(f"\nFirst run done ({(time.time() - began) / 60:.1f} minutes in). The two tables are that run alone", flush=True)

        woke["after"] = rest(base, args.idle_minutes, sleep)
        print(f"The service answered after {woke['after']['seconds']:.1f} seconds", flush=True)
        firsts["after"] = first_requests(base, people, send)
        trips += round_trips(base, send)
        after = send_all(base, people, "after", send)
        checked_after = check_suggestions(base, people, before, send)  # the suggestions from before the sleep
        print(f"Second run done ({(time.time() - began) / 60:.1f} minutes in). Trying the rate limit", flush=True)
        tried = try_the_limit(base, people[0], args.rate_limit, args.rate_window, sleep)
    except FAILED as lost:
        raise SystemExit(f"The connection to {base} failed, so nothing was written ({lost}).")

    requests, compared = pd.concat([before, after], ignore_index=True), compare(before, after)
    about.update(base=base, date=now.date().isoformat(), time=f"{now:%H:%M}", limit=args.rate_limit,
                 window=args.rate_window, refused=send.refused, resent=send.resent)
    name = f"api_live_{about['steps']}_steps.md"
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / name).write_text(report(requests, trips, woke, firsts, compared, checked_before, checked_after, tried, about))
    event = "the sleep" if asleep(woke["after"]) else "the wait"
    for table in (score_table(requests), recourse_table(requests), wake_table(woke, firsts)):
        print("\n" + table.to_string(index=False))
    print("\n" + waking_notes(woke))
    print(what_differed(compared, event))
    print(limit_sentence(tried, args.rate_limit, args.rate_window))
    print(claims_sentence(tried["claimed"]))
    print(f"\nWrote reports/{name} ({(time.time() - began) / 60:.1f} minutes)")


if __name__ == "__main__":
    main()
