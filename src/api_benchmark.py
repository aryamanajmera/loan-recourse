"""Time the API inside a container held to the limits of Render's free web service.

The service is meant for Render's free tier, which gives it a tenth of a CPU and 512 MB of
memory. This script starts the image under those two limits with Docker and measures what a
caller would see: how long /score and /recourse take under each model, how much memory the
service uses and how long it takes to start. It then stops the container, starts it again,
sends every request a second time and checks that every answer is the same. It writes
reports/api_benchmark.md.

The applicants are the app's four examples and twenty made up ones. Requests go one at a
time from this machine, so the times hold no network and no waiting behind another caller.

Run from the project root, with Docker running:
  docker build -t loan-recourse-api .
  python -m src.api_benchmark      # writes reports/api_benchmark.md

The full run took about 20 minutes on my M3 Mac.
"""
import argparse
import datetime
import http.client
import json
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from .config import MODEL_NAMES, REPORTS_DIR, SEED
from .examples import EXAMPLES
from .search import STEPS
from .search_audit import markdown

IMAGE = "loan-recourse-api"         # the name the image is built under
CONTAINER = "loan-recourse-benchmark"
CPUS, MEMORY_MB = 0.1, 512          # what Render's free web service gives a container
PORT = 10000                        # the port the service listens on inside the container
MADE_UP = 20                        # made up applicants on top of the app's four examples
FIRST = "gradient_boosting"         # the model of the first requests after a start, the app's default
START_TIMEOUT = 300                 # seconds to wait for a started container to answer
REQUEST_TIMEOUT = 300               # seconds to wait for one answer

# The three kinds of /recourse answer. They take very different times, so they are timed apart.
APPROVED, SUGGESTIONS, NONE = "approved, so no search", "declined, with suggestions", "declined, no suggestion"

# Peak memory, read inside the container: everything the kernel counts against the limit
# (the first file on newer kernels, the second on older ones) and the server process alone.
READ_MEMORY = ("cat /sys/fs/cgroup/memory.peak 2>/dev/null || cat /sys/fs/cgroup/memory/memory.max_usage_in_bytes "
               "2>/dev/null || echo unknown; grep VmHWM /proc/1/status || echo unknown")

A_NUMBER = object()  # stands where a number was, in without_numbers()

DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never through a proxy: the service is local


# ---------------------------------------------------------------------------
# The applicants and the requests
# ---------------------------------------------------------------------------

def applicants(n: int = MADE_UP, seed: int = SEED) -> list:
    """The applicants every request is made for, written the way a caller writes them: the
    app's four examples, then `n` more drawn from plain ranges. None is a row from the dataset."""
    rng = np.random.default_rng(seed)
    made_up = [dict(
        revolving_utilization=int(rng.integers(0, 121)),
        monthly_income=int(rng.choice([1500, 2500, 3500, 4200, 5400, 7000, 9500, 15000])),
        monthly_debt=int(rng.choice([0, 300, 800, 1500, 1900, 3000])),
        open_credit_lines=int(rng.integers(0, 20)),
        real_estate_loans=int(rng.integers(0, 4)),
        age=int(rng.integers(21, 80)),
        dependents=int(rng.integers(0, 5)),
        late_30_59=int(rng.choice([0, 0, 1, 2, 3])),
        late_60_89=int(rng.choice([0, 0, 0, 1, 2])),
        late_90=int(rng.choice([0, 0, 0, 1, 2])),
    ) for _ in range(n)]
    return [dict(values) for values in EXAMPLES.values()] + made_up


def ask(base: str, path: str, body: dict | None = None, timeout: float = REQUEST_TIMEOUT) -> tuple:
    """One request to the service at `base`. Returns the status, the body exactly as it arrived
    and the seconds from sending the request to holding the whole answer."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    try:
        with DIRECT.open(request, timeout=timeout) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as refused:
        status, raw = refused.code, refused.read()
    return status, raw, time.perf_counter() - started


def answered(base: str, path: str, body: dict) -> tuple:
    """The answer to a request that has to succeed and the seconds it took."""
    status, raw, seconds = ask(base, path, body)
    if status != 200:
        raise SystemExit(f"{path} answered {status} under {body['model']}, so nothing was measured:\n"
                         f"{raw.decode(errors='replace')[:500]}")
    return raw, seconds


def kind_of(answer: dict) -> str:
    """Which of the three kinds a /recourse answer is."""
    if answer["decision"] == "approved":
        return APPROVED
    return SUGGESTIONS if answer["suggestions"] else NONE


def first_requests(base: str, people: list, send=None) -> dict:
    """The first /score and the first /recourse after a start, timed, for the first applicant
    under the app's default model. Then one of each under the other models, so that no model
    is asked for the first time inside the timed requests. `send` sends one request in place
    of answered(), here and below, for a caller that has to keep under a rate limit."""
    send = send or answered
    first = {}
    for name in [FIRST, *(name for name in MODEL_NAMES if name != FIRST)]:
        for path in ("/score", "/recourse"):
            _, seconds = send(base, path, dict(model=name, **people[0]))
            first.setdefault(path, seconds)
    return first


def send_all(base: str, people: list, run: str, send=None) -> pd.DataFrame:
    """/score and /recourse for every applicant under every model, one request at a time.
    One row per request: what was asked, the seconds it took and the answer as it arrived."""
    send = send or answered
    rows = []
    for i, values in enumerate(people):
        for name in MODEL_NAMES:
            body = dict(model=name, **values)
            raw, seconds = send(base, "/score", body)
            rows.append(dict(run=run, path="/score", model=name, applicant=i, kind="", seconds=seconds, raw=raw))
            raw, seconds = send(base, "/recourse", body)
            rows.append(dict(run=run, path="/recourse", model=name, applicant=i, kind=kind_of(json.loads(raw)),
                             seconds=seconds, raw=raw))
        if (i + 1) % 4 == 0 or i + 1 == len(people):
            print(f"  {i + 1} of {len(people)} applicants done", flush=True)
    return pd.DataFrame(rows)


def check_suggestions(base: str, people: list, requests: pd.DataFrame, send=None) -> pd.DataFrame:
    """Send every suggestion in these /recourse answers to /score with its changes made, the
    way a caller would check it. One row per suggestion: the risk the suggestion showed and
    the risk /score gives now."""
    send = send or answered
    rows = []
    for _, row in requests[requests["path"] == "/recourse"].iterrows():
        for suggestion in json.loads(row["raw"])["suggestions"]:
            changed = {field: change["to"] for field, change in suggestion["changes"].items()}
            raw, _ = send(base, "/score", {"model": row["model"], **people[row["applicant"]], **changed})
            rows.append(dict(model=row["model"], shown=suggestion["estimated_default_risk_after"],
                             scored=json.loads(raw)["estimated_default_risk"]))
    return pd.DataFrame(rows, columns=["model", "shown", "scored"])


# ---------------------------------------------------------------------------
# The container
# ---------------------------------------------------------------------------

def docker(*arguments: str) -> str:
    """Run one docker command and return what it printed. Stops with docker's own words when
    the command fails. `docker logs` prints what a container wrote to its error stream on its
    own error stream. A server logs there, so for that command both streams are returned."""
    try:
        done = subprocess.run(["docker", *arguments], capture_output=True, text=True)
    except FileNotFoundError:
        raise SystemExit("The docker command was not found. Install Docker and start it, then run this again.")
    if done.returncode != 0:
        raise SystemExit(f"docker {' '.join(arguments)} failed:\n{done.stderr.strip()}")
    return (done.stdout + done.stderr if arguments[0] == "logs" else done.stdout).strip()


class Container:
    """The service in a container held to Render's limits. `docker` runs a docker command,
    so a test can stand in for Docker."""

    def __init__(self, image: str, steps: int, docker=docker, name: str = CONTAINER):
        self.image, self.steps, self.docker, self.name = image, steps, docker, name
        self.base = None  # where the service answers, once it is up

    def facts(self) -> dict:
        """What the report says about the image and about Docker. Stops if the image has not
        been built."""
        if not self.docker("image", "ls", "--quiet", self.image):
            raise SystemExit(f"There is no image called {self.image}. Build it first:\n  docker build -t {self.image} .")
        version, architecture = self.docker("info", "--format", "{{.ServerVersion}} {{.Architecture}}").split()[:2]
        return {"docker": version, "architecture": architecture}

    def run(self) -> float:
        """Create the container and start it. Returns the seconds from the docker command to
        the first answer from /health."""
        self.remove()  # one left behind by a run that was stopped halfway
        began = time.perf_counter()
        self.docker("run", "--detach", "--name", self.name, f"--cpus={CPUS}", f"--memory={MEMORY_MB}m",
                    f"--memory-swap={MEMORY_MB}m",  # the same number as the memory: no swap on top of it
                    "--publish", f"127.0.0.1::{PORT}",  # any free port on this machine, reachable from it alone
                    "--env", f"SEARCH_STEPS={self.steps}",
                    "--env", "RATE_LIMIT=1000000",  # the benchmark sends more requests than the rate limit allows
                    self.image)
        return self.up(began)

    def restart(self) -> float:
        """Stop the container and start it again. Returns the seconds from the start command
        to the first answer from /health."""
        self.docker("stop", self.name)
        began = time.perf_counter()
        self.docker("start", self.name)
        return self.up(began)

    def up(self, began: float) -> float:
        """Wait for the first answer from /health and return the seconds since `began`."""
        self.base = "http://" + self.docker("port", self.name, f"{PORT}/tcp").splitlines()[0]
        while True:
            try:
                if ask(self.base, "/health", timeout=2)[0] == 200:
                    return time.perf_counter() - began
            except (OSError, http.client.HTTPException):
                pass  # not listening yet
            if not self.running():
                raise SystemExit(self.what_happened())
            if time.perf_counter() - began > START_TIMEOUT:
                raise SystemExit(f"The service did not answer within {START_TIMEOUT} seconds of starting. {self.what_happened()}")
            time.sleep(0.05)

    def running(self) -> bool:
        return self.docker("inspect", "--format", "{{.State.Running}}", self.name) == "true"

    def what_happened(self) -> str:
        """What became of the container, for when the measurement cannot go on."""
        if self.docker("inspect", "--format", "{{.State.OOMKilled}}", self.name) == "true":
            state = f"The container was stopped for needing more than the {MEMORY_MB} MB it was given."
        elif self.running():
            state = "The container is still running."
        else:
            code = self.docker("inspect", "--format", "{{.State.ExitCode}}", self.name)
            state = f"The container stopped by itself with exit code {code}."
        return f"{state} Its last lines were:\n{self.docker('logs', '--tail', '15', self.name)}"

    def memory(self) -> dict:
        """Peak memory since the last start in MB: of the whole container as the kernel counts
        it against the limit and of the server process alone. None where it cannot be read."""
        if not self.running():
            raise SystemExit(self.what_happened())
        container, process = self.docker("exec", self.name, "sh", "-c", READ_MEMORY).splitlines()[:2]
        return {"container": int(container) / 2 ** 20 if container.isdigit() else None,
                "process": int(process.split()[1]) / 2 ** 10 if process.startswith("VmHWM") else None}

    def remove(self) -> None:
        if self.docker("ps", "--all", "--quiet", "--filter", f"name=^{self.name}$"):
            self.docker("rm", "--force", self.name)


def processor() -> str:
    """This machine's processor by name, because every time in the report depends on it."""
    try:
        if sys.platform == "darwin":
            asked = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
            return asked.stdout.strip() or platform.machine()
        with open("/proc/cpuinfo") as lines:
            return next(line.split(":", 1)[1].strip() for line in lines if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.machine()


# ---------------------------------------------------------------------------
# Before the restart against after it
# ---------------------------------------------------------------------------

def numbers(answer, where: str = "") -> dict:
    """Every number in an answer by where it sits, such as suggestions.0.distance."""
    if isinstance(answer, dict):
        answer = list(answer.items())
    elif isinstance(answer, list):
        answer = list(enumerate(answer))
    else:
        return {where: answer} if isinstance(answer, (int, float)) and not isinstance(answer, bool) else {}
    found = {}
    for key, value in answer:
        found.update(numbers(value, f"{where}.{key}" if where else str(key)))
    return found


def without_numbers(answer):
    """An answer with every number replaced by the word for one, so two answers can be compared
    on the rest: the same fields, the same words and a number wherever the other has one."""
    if isinstance(answer, dict):
        return {key: without_numbers(value) for key, value in answer.items()}
    if isinstance(answer, list):
        return [without_numbers(value) for value in answer]
    return A_NUMBER if isinstance(answer, (int, float)) and not isinstance(answer, bool) else answer


def gap(before: bytes, after: bytes) -> float:
    """How far apart two answers to the same request are: 0 only when they are byte for byte
    the same, the largest difference between two of their numbers when only numbers differ and
    infinity when anything else does, such as the decision or which fields a suggestion changes."""
    if before == after:
        return 0.0
    one, other = json.loads(before), json.loads(after)
    if without_numbers(one) != without_numbers(other):
        return float("inf")
    one, other = numbers(one), numbers(other)  # the same places in both, because the rest is the same
    largest = max((abs(one[where] - other[where]) for where in one), default=0.0)
    return largest or float("inf")  # no number differs, so the bytes differ in something else


def compare(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Each request's two answers side by side. `before` and `after` are what send_all() returned
    for the same applicants, so their rows line up."""
    keys = ["path", "model", "applicant"]
    if not before[keys].equals(after[keys]):
        raise ValueError("the two runs did not send the same requests in the same order")
    return before[keys].assign(gap=[gap(one, other) for one, other in zip(before["raw"], after["raw"])])


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

def timing(seconds: pd.Series) -> dict:
    return {"requests": len(seconds), "median seconds": f"{seconds.median():.2f}", "slowest": f"{seconds.max():.2f}"}


def score_table(requests: pd.DataFrame) -> pd.DataFrame:
    scores = requests[requests["path"] == "/score"]
    return pd.DataFrame([{"model": label, **timing(scores.loc[scores["model"] == name, "seconds"])}
                         for name, label in MODEL_NAMES.items()])


def recourse_table(requests: pd.DataFrame) -> pd.DataFrame:
    """One row per model and kind of answer. A kind no applicant got under a model is left out."""
    rows = []
    for name, label in MODEL_NAMES.items():
        for kind in (APPROVED, SUGGESTIONS, NONE):  # only the /recourse requests have a kind
            seconds = requests.loc[(requests["model"] == name) & (requests["kind"] == kind), "seconds"]
            if len(seconds):
                rows.append({"model": label, "applicant": kind, **timing(seconds)})
    return pd.DataFrame(rows)


def pace_table(requests: pd.DataFrame) -> pd.DataFrame:
    """How many declined applicants the service can answer a minute when it does nothing else.
    One search runs at a time, so that is 60 seconds over the median time of one."""
    declined = requests[(requests["path"] == "/recourse") & (requests["kind"] != APPROVED)]
    rows = []
    for name, label in MODEL_NAMES.items():
        seconds = declined.loc[declined["model"] == name, "seconds"]
        if len(seconds):
            rows.append({"model": label, "requests": len(seconds), "median seconds": f"{seconds.median():.2f}",
                         "answers a minute at that pace": int(60 // seconds.median())})
    return pd.DataFrame(rows)


def megabytes(amount) -> str:
    return "not available" if amount is None else f"{amount:.0f}"


def memory_table(memory: dict) -> pd.DataFrame:
    """`memory` holds what Container.memory() returned before the restart and after it."""
    rows = [("counted by the kernel against the limit", "container"), ("in use by the server process", "process")]
    return pd.DataFrame([{"peak memory in MB": label, "first start": megabytes(memory["before"][key]),
                          "after the restart": megabytes(memory["after"][key])} for label, key in rows])


def start_table(starts: dict, firsts: dict) -> pd.DataFrame:
    rows = [("from the start command to the first answer from /health", starts),
            (f"the first /score, under {MODEL_NAMES[FIRST]}", {run: first["/score"] for run, first in firsts.items()}),
            (f"the first /recourse, under {MODEL_NAMES[FIRST]}", {run: first["/recourse"] for run, first in firsts.items()})]
    return pd.DataFrame([{"seconds": label, "first start": f"{took['before']:.2f}", "after the restart": f"{took['after']:.2f}"}
                         for label, took in rows])


def restart_table(compared: pd.DataFrame, checked_before: pd.DataFrame, checked_after: pd.DataFrame,
                  event: str = "the restart") -> pd.DataFrame:
    """Per model: how many answers were the same after the restart and how many suggestions
    got from /score exactly the risk they showed, before the restart and after it. `event` is
    what came between the two runs, here and in what_differed()."""
    def matched(checked: pd.DataFrame, name: str) -> int:
        mine = checked[checked["model"] == name]
        return int((mine["shown"] == mine["scored"]).sum())
    rows = []
    for name, label in MODEL_NAMES.items():
        mine = compared[compared["model"] == name]
        rows.append({"model": label, "answers compared": len(mine), f"same after {event}": int((mine["gap"] == 0).sum()),
                     "suggestions": int((checked_before["model"] == name).sum()),
                     f"same risk from /score before {event}": matched(checked_before, name),
                     "same risk from /score after it": matched(checked_after, name)})
    return pd.DataFrame(rows)


def what_differed(compared: pd.DataFrame, event: str = "the restart") -> str:
    """One sentence on the answers that changed across the restart."""
    changed = compared[compared["gap"] > 0]
    if changed.empty:
        return f"Every answer after {event} was byte for byte the answer before it."
    more, only_numbers = changed[np.isinf(changed["gap"])], changed[np.isfinite(changed["gap"])]
    parts = [f"{len(changed)} of the {len(compared)} answers changed across {event}."]
    if len(only_numbers):
        parts.append(f"In {len(only_numbers)} only numbers changed, by {only_numbers['gap'].max():.1e} at most.")
    if len(more):
        parts.append(f"In {len(more)} something other than a number changed, such as the decision or a suggestion.")
    return " ".join(parts)


def report(requests: pd.DataFrame, memory: dict, starts: dict, firsts: dict, compared: pd.DataFrame,
           checked_before: pd.DataFrame, checked_after: pd.DataFrame, facts: dict, steps: int) -> str:
    """reports/api_benchmark.md as text. `requests` holds both runs."""
    people = requests["applicant"].nunique()
    return "\n\n".join([
        "# API benchmark",

        f"What the API costs inside a container held to the limits of Render's free web service: {CPUS} CPU "
        f"and {MEMORY_MB} MB of memory with no swap. The container ran the image this repo's `Dockerfile` builds. "
        f"{people} applicants were sent to `/score` and `/recourse` under each of the four models, one request at "
        "a time. Then the container was stopped and started again and every request was sent a second time. "
        "The applicants are the app's examples and made up ones. None is a row from the dataset.",

        f"Made by `python -m src.api_benchmark` on {facts['date']} with {steps} values per feature in the search. "
        f"Machine: {facts['processor']}. Docker {facts['docker']}, running {facts['architecture']} containers.",

        "Read every number here with these limits in mind:\n"
        "- The times come from this one machine. A tenth of one of its processor cores is not a tenth of one of "
        "Render's, so the same service will be faster or slower there.\n"
        "- The requests came from the same machine, one at a time. The times hold no network and no waiting "
        "behind another caller.\n"
        "- The applicants are made up. How long a search takes depends on the applicant, so real applicants "
        "would give other medians.\n"
        "- The start times begin when Docker is told to start the container. The time Render takes to wake a "
        "sleeping service comes on top.\n"
        "- The restart was on the same machine with the same image. Whether the answers stay the same on other "
        "hardware was not tested.\n"
        "- The service's rate limit was lifted for the measurement.",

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
        "declined applicant, rounded down: what the service can answer in a minute when every request is a "
        "declined applicant under that model and nothing else is asked of it.",
        markdown(pace_table(requests)),

        "## Memory",
        f"The limit was {MEMORY_MB} MB. The kernel stops a container that cannot stay under it, which did not "
        "happen. Each number is the peak since that start. The two rows count differently and the larger one "
        "is the one to hold against the limit. The kernel's count leaves out files it still held in its cache "
        "from an earlier run. The process's count is the memory the server process had in use, its libraries "
        "included.",
        markdown(memory_table(memory)),

        "## Starting",
        "The last two rows are the first requests after each start. The tables above leave them out.",
        markdown(start_table(starts, firsts)),

        "## The same answers after a restart",
        "Every request of the first run was sent again after the restart and the two answers were compared "
        "byte for byte. Each suggestion returned before the restart was also sent to `/score` with its changes "
        "made, once before the restart and once after it. Each time the risk was compared with the one the "
        "suggestion showed.",
        markdown(restart_table(compared, checked_before, checked_after)),
        what_differed(compared),
    ]) + "\n"


def main(arguments: list | None = None, docker=docker) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=STEPS,
                        help="values the search tries per feature. Any number but the default writes to a file "
                             "of its own, so the main report is not replaced")
    parser.add_argument("--image", default=IMAGE, help="the image to measure")
    args = parser.parse_args(arguments)
    if args.steps < 2:
        parser.error("--steps has to be 2 or more")
    began = time.time()

    people = applicants()
    container = Container(args.image, args.steps, docker)
    facts = {**container.facts(), "processor": processor(), "date": datetime.date.today().isoformat()}
    starts, firsts, memory = {}, {}, {}
    try:
        starts["before"] = container.run()
        print(f"The service answered {starts['before']:.1f} seconds after it was started")
        firsts["before"] = first_requests(container.base, people)
        before = send_all(container.base, people, "before")
        checked_before = check_suggestions(container.base, people, before)
        memory["before"] = container.memory()
        print(f"First run done ({(time.time() - began) / 60:.1f} minutes in). Restarting the container")

        starts["after"] = container.restart()
        firsts["after"] = first_requests(container.base, people)
        after = send_all(container.base, people, "after")
        checked_after = check_suggestions(container.base, people, before)  # the suggestions from before the restart
        memory["after"] = container.memory()
    except (OSError, http.client.HTTPException) as lost:  # the service went away in the middle of it
        raise SystemExit(f"The service stopped answering, so nothing was measured ({lost}). {container.what_happened()}")
    finally:
        container.remove()

    requests, compared = pd.concat([before, after], ignore_index=True), compare(before, after)
    suffix = "" if args.steps == STEPS else f"_{args.steps}_steps"
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / f"api_benchmark{suffix}.md").write_text(
        report(requests, memory, starts, firsts, compared, checked_before, checked_after, facts, args.steps))
    for table in (score_table(requests), recourse_table(requests), memory_table(memory)):
        print("\n" + table.to_string(index=False))
    print("\n" + what_differed(compared))
    print(f"\nWrote reports/api_benchmark{suffix}.md ({(time.time() - began) / 60:.1f} minutes)")


if __name__ == "__main__":
    main()
