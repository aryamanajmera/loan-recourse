"""The benchmark that times the API in a container and the image it measures.

No test here needs Docker. LocalDocker stands in for the docker command and runs the real
service as a local process, so the whole benchmark runs against real answers. The tables are
checked on made up timings where every number can be worked out by hand."""
import json
import os
import re
import socket
import subprocess
import sys

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.schemas import RULES, Applicant
from api.service import Settings, create_app
from src import api_benchmark as bench
from src.api_benchmark import APPROVED, NONE, SUGGESTIONS, Container
from src.config import MODEL_NAMES, ROOT
from src.examples import EXAMPLES

LABELS = list(MODEL_NAMES.values())
PLAIN, RULES_MODEL = "gradient_boosting", "gradient_boosting_monotone"


class LocalDocker:
    """Stands in for the docker command. `run` and `start` start the service as a local
    process on a free port, `stop` and `rm` end it and the rest answer the way docker does."""

    def __init__(self, image: str = bench.IMAGE, memory: str = "268435456\nVmHWM:\t  204800 kB"):
        self.image, self.memory = image, memory
        self.commands, self.settings, self.process, self.port, self.exists = [], {}, None, None, False

    def __call__(self, *arguments: str) -> str:
        self.commands.append(arguments)
        command = arguments[0]
        if command == "image":
            return "0123456789ab" if arguments[-1] == self.image else ""
        if command == "info":
            return "29.0.0 aarch64"
        if command == "ps":
            return "0123456789ab" if self.exists else ""
        if command == "run":
            self.settings = dict(setting.split("=") for flag, setting in zip(arguments, arguments[1:]) if flag == "--env")
            self.exists = True
        if command in ("run", "start"):
            with socket.socket() as free:  # a new port at every start, as docker gives one
                free.bind(("127.0.0.1", 0))
                self.port = free.getsockname()[1]
            self.process = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(self.port)],
                                            cwd=ROOT, env={**os.environ, **self.settings},
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if command in ("stop", "rm") and self.process:
            self.process.terminate()
            self.process.wait(30)
            self.exists = self.exists and command != "rm"
        if command == "port":
            return f"127.0.0.1:{self.port}"
        if command == "inspect":
            running = str(self.process.poll() is None).lower()
            return {"{{.State.Running}}": running, "{{.State.OOMKilled}}": "false", "{{.State.ExitCode}}": "0"}[arguments[2]]
        if command == "exec":
            return self.memory
        return ""

    def issued(self, command: str) -> list:
        return [arguments for arguments in self.commands if arguments[0] == command]


class Scripted:
    """Stands in for the docker command with fixed answers, for the cases a real service never gets to."""

    def __init__(self, **answers):
        self.answers, self.commands = answers, []

    def __call__(self, *arguments: str) -> str:
        self.commands.append(arguments)
        for key, answer in self.answers.items():
            if key in " ".join(arguments):
                return answer
        return ""


PEOPLE = bench.applicants()[:3]  # declined with suggestions, approved and declined with none under plain XGBoost


@pytest.fixture(scope="module")
def service():
    """The real service as a local process, started through the benchmark's own Container."""
    docker = LocalDocker()
    container = Container(bench.IMAGE, steps=5, docker=docker)
    container.run()
    yield container
    container.remove()
    assert docker.process.poll() is not None


@pytest.fixture(scope="module")
def sent(service):
    return bench.send_all(service.base, PEOPLE, "before")


# ---------------------------------------------------------------------------
# The applicants and the requests
# ---------------------------------------------------------------------------

def test_the_applicants_are_the_examples_and_made_up_ones_the_api_accepts():
    people = bench.applicants()
    assert len(people) == len(EXAMPLES) + bench.MADE_UP == 24
    assert people[:4] == list(EXAMPLES.values())
    assert people == bench.applicants() and people[4:] != bench.applicants(seed=1)[4:]
    for values in people:
        assert list(values) == list(RULES)
        assert all(isinstance(value, int) for value in values.values())
        Applicant.model_validate(dict(model=PLAIN, **values))


def test_every_model_gives_every_kind_of_answer(models, meta):
    """Otherwise a row of the report's /recourse table would be missing."""
    client = TestClient(create_app(Settings(rate_limit=100_000), models=models, meta=meta))
    for name in MODEL_NAMES:
        kinds = {bench.kind_of(client.post("/recourse", json=dict(model=name, **values)).json())
                 for values in bench.applicants()}
        assert kinds == {APPROVED, SUGGESTIONS, NONE}


def test_the_three_kinds_of_answer():
    assert bench.kind_of({"decision": "approved", "suggestions": []}) == APPROVED
    assert bench.kind_of({"decision": "declined", "suggestions": [{"label": "Closest"}]}) == SUGGESTIONS
    assert bench.kind_of({"decision": "declined", "suggestions": []}) == NONE


def test_ask_returns_the_status_the_body_and_the_time(service):
    status, raw, seconds = bench.ask(service.base, "/health")
    assert (status, json.loads(raw)) == (200, {"status": "ok"}) and 0 < seconds < 30
    status, raw, _ = bench.ask(service.base, "/score", {"model": PLAIN, **PEOPLE[0], "age": 17})
    assert status == 422 and json.loads(raw)["errors"][0]["field"] == "age"
    assert bench.ask(service.base, "/nowhere")[0] == 404


def test_a_refused_request_stops_the_benchmark(service):
    with pytest.raises(SystemExit) as stopped:
        bench.answered(service.base, "/recourse", {"model": PLAIN, **PEOPLE[0], "age": 17})
    assert "/recourse answered 422 under gradient_boosting" in str(stopped.value)


def test_the_first_requests_are_timed_for_the_default_model(service, monkeypatch):
    asked = []
    real = bench.answered
    monkeypatch.setattr(bench, "answered", lambda base, path, body: asked.append((path, body)) or real(base, path, body))
    first = bench.first_requests(service.base, PEOPLE)
    assert list(first) == ["/score", "/recourse"] and all(seconds > 0 for seconds in first.values())
    assert [(path, body["model"]) for path, body in asked[:2]] == [("/score", PLAIN), ("/recourse", PLAIN)]
    assert {body["model"] for _, body in asked} == set(MODEL_NAMES) and len(asked) == 8
    assert all(body == dict(model=body["model"], **PEOPLE[0]) for _, body in asked)

    took = iter(range(1, 9))  # the first request takes 1 second, the second 2 and so on
    monkeypatch.setattr(bench, "answered", lambda base, path, body: (b"{}", next(took)))
    assert bench.first_requests(service.base, PEOPLE) == {"/score": 1, "/recourse": 2}


def test_send_all_asks_both_endpoints_for_everyone_under_every_model(service, sent):
    assert len(sent) == len(PEOPLE) * len(MODEL_NAMES) * 2
    assert list(sent.columns) == ["run", "path", "model", "applicant", "kind", "seconds", "raw"]
    assert sent[["path", "model", "applicant"]].drop_duplicates().shape[0] == len(sent)
    assert (sent["run"] == "before").all() and (sent["seconds"] > 0).all()
    for _, row in sent.iterrows():
        body = dict(model=row["model"], **PEOPLE[row["applicant"]])
        assert row["raw"] == bench.ask(service.base, row["path"], body)[1]
        answer = json.loads(row["raw"])
        assert row["kind"] == ("" if row["path"] == "/score" else bench.kind_of(answer))
    plain = sent[(sent["model"] == PLAIN) & (sent["path"] == "/recourse")]
    assert list(plain["kind"]) == [SUGGESTIONS, APPROVED, NONE]


def test_each_row_holds_the_time_and_the_answer_of_its_own_request(monkeypatch):
    answers = {"/score": (b'{"decision": "declined"}', 0.25),
               "/recourse": (b'{"decision": "declined", "suggestions": []}', 4.5)}
    monkeypatch.setattr(bench, "answered", lambda base, path, body: answers[path])
    rows = bench.send_all("http://nowhere", PEOPLE[:2], "after")
    assert rows["path"].tolist() == ["/score", "/recourse"] * 8 and (rows["run"] == "after").all()
    assert rows["seconds"].tolist() == [0.25, 4.5] * 8 and rows["raw"].tolist() == [answers["/score"][0], answers["/recourse"][0]] * 8
    assert rows["kind"].tolist() == ["", NONE] * 8
    assert rows["model"].tolist() == [name for _ in range(2) for name in MODEL_NAMES for _ in range(2)]
    assert rows["applicant"].tolist() == [0] * 8 + [1] * 8


def test_every_suggestion_is_sent_to_score_with_its_changes_made(service, sent, monkeypatch):
    asked = []
    real = bench.answered
    monkeypatch.setattr(bench, "answered", lambda base, path, body: asked.append((path, body)) or real(base, path, body))
    checked = bench.check_suggestions(service.base, PEOPLE, sent)
    shown = [(row["model"], row["applicant"], suggestion) for _, row in sent[sent["path"] == "/recourse"].iterrows()
             for suggestion in json.loads(row["raw"])["suggestions"]]
    assert len(checked) == len(shown) == len(asked) > 4
    for (path, body), (name, i, suggestion) in zip(asked, shown):
        changed = {field: change["to"] for field, change in suggestion["changes"].items()}
        assert path == "/score" and body == {"model": name, **PEOPLE[i], **changed} and changed
    assert list(checked["model"]) == [name for name, _, _ in shown]
    assert list(checked["shown"]) == [suggestion["estimated_default_risk_after"] for _, _, suggestion in shown]
    assert (checked["shown"] == checked["scored"]).all()  # the contract's promise, on a real server

    monkeypatch.setattr(bench, "answered", lambda base, path, body: (b'{"estimated_default_risk": 0.75}', 0.1))
    off = bench.check_suggestions(service.base, PEOPLE, sent)  # a service whose /score says something else
    assert list(off["shown"]) == list(checked["shown"]) and (off["scored"] == 0.75).all()


def test_the_requests_can_go_through_another_sender(service, sent, monkeypatch):
    """src/api_live.py sends the same requests through a caller that keeps under a rate limit."""
    asked, real = [], bench.answered
    monkeypatch.setattr(bench, "answered", refused)  # so nothing here can go the usual way

    def send(base, path, body):
        asked.append((base, path, body))
        return real(base, path, body)
    first = bench.first_requests(service.base, PEOPLE, send)
    assert list(first) == ["/score", "/recourse"] and len(asked) == 8
    rows = bench.send_all(service.base, PEOPLE, "before", send)
    assert rows["raw"].tolist() == sent["raw"].tolist() and len(asked) == 8 + len(sent)
    checked = bench.check_suggestions(service.base, PEOPLE, sent, send)
    assert len(checked) > 4 and len(asked) == 8 + len(sent) + len(checked) and (checked["shown"] == checked["scored"]).all()
    assert all(base == service.base for base, _, _ in asked)


def test_with_no_suggestion_anywhere_nothing_is_checked(service, sent):
    none = sent[sent["kind"] != SUGGESTIONS]
    assert list(bench.check_suggestions(service.base, PEOPLE, none).columns) == ["model", "shown", "scored"]
    assert bench.check_suggestions(service.base, PEOPLE, none).empty


# ---------------------------------------------------------------------------
# The container
# ---------------------------------------------------------------------------

def test_the_container_is_held_to_renders_limits():
    docker = LocalDocker()
    container = Container("some-image", steps=7, docker=docker)
    try:
        assert container.run() > 0
        assert docker.issued("run") == [(
            "run", "--detach", "--name", "loan-recourse-benchmark", "--cpus=0.1", "--memory=512m", "--memory-swap=512m",
            "--publish", "127.0.0.1::10000", "--env", "SEARCH_STEPS=7", "--env", "RATE_LIMIT=1000000", "some-image")]
        assert container.base == f"http://127.0.0.1:{docker.port}"
        assert docker.issued("rm") == []  # nothing was left over to remove
        # both settings reached the service: its docs page prints the grid size and 40 requests in a row
        # are more than the 30 a minute it allows when left alone
        assert "has up to 7 values" in bench.ask(container.base, "/openapi.json")[1].decode()
        assert all(bench.ask(container.base, "/score", dict(model=PLAIN, **PEOPLE[0]))[0] == 200 for _ in range(40))
    finally:
        container.remove()
    assert docker.issued("rm") == [("rm", "--force", "loan-recourse-benchmark")] and docker.process.poll() is not None


def test_a_restart_stops_the_container_and_starts_it_on_a_port_read_again():
    docker = LocalDocker()
    container = Container(bench.IMAGE, steps=5, docker=docker)
    try:
        container.run()
        first, old = docker.process, container.base
        assert container.restart() > 0
        assert [arguments[0] for arguments in docker.commands if arguments[0] in ("run", "stop", "start")] == ["run", "stop", "start"]
        assert first.poll() is not None and docker.process is not first
        assert container.base == f"http://127.0.0.1:{docker.port}" != old
        assert bench.ask(container.base, "/health")[0] == 200
    finally:
        container.remove()


def test_a_container_left_over_from_a_stopped_run_is_removed_first(monkeypatch):
    docker = Scripted(ps="0123456789ab", port="127.0.0.1:1")
    monkeypatch.setattr(bench, "ask", lambda *args, **kwargs: (200, b"{}", 0.0))
    Container(bench.IMAGE, 5, docker).run()
    assert [arguments[0] for arguments in docker.commands][:3] == ["ps", "rm", "run"]
    # by its exact name: a container whose name only starts the same way is not this one
    assert docker.commands[0] == ("ps", "--all", "--quiet", "--filter", "name=^loan-recourse-benchmark$")


def test_the_time_to_start_again_leaves_out_the_time_to_stop(monkeypatch):
    class SlowToStop(Scripted):
        def __call__(self, *arguments):
            if arguments[0] == "stop":
                __import__("time").sleep(0.6)
            return super().__call__(*arguments)
    monkeypatch.setattr(bench, "ask", lambda *args, **kwargs: (200, b"{}", 0.0))
    assert Container(bench.IMAGE, 5, SlowToStop(port="127.0.0.1:1")).restart() < 0.5


def test_a_missing_image_says_how_to_build_it():
    with pytest.raises(SystemExit) as stopped:
        Container("loan-recourse-api", 51, Scripted()).facts()
    assert "docker build -t loan-recourse-api ." in str(stopped.value)
    assert Container("x", 51, Scripted(image="0123456789ab", info="29.8.2 aarch64 extra")).facts() == {
        "docker": "29.8.2", "architecture": "aarch64"}


def refused(*args, **kwargs):
    raise ConnectionRefusedError("nobody is listening")


@pytest.mark.parametrize("killed, said", [
    ("true", "The container was stopped for needing more than the 512 MB it was given. Its last lines were:\nthe log"),
    ("false", "The container stopped by itself with exit code 3. Its last lines were:\nthe log")])
def test_a_container_that_stops_says_why(monkeypatch, killed, said):
    monkeypatch.setattr(bench, "ask", refused)
    docker = Scripted(Running="false", OOMKilled=killed, ExitCode="3", logs="the log", port="127.0.0.1:1")
    with pytest.raises(SystemExit) as stopped:
        Container(bench.IMAGE, 5, docker).run()
    assert str(stopped.value) == said
    with pytest.raises(SystemExit) as stopped:  # stopped between two requests: reading its memory says so too
        Container(bench.IMAGE, 5, docker).memory()
    assert str(stopped.value) == said


def test_only_a_200_from_health_counts_as_up(monkeypatch):
    statuses = [503, 404, 200, 200]
    monkeypatch.setattr(bench, "ask", lambda base, path, **kwargs: (statuses.pop(0), b"{}", 0.0))
    container = Container(bench.IMAGE, 5, Scripted(Running="true", port="127.0.0.1:1"))
    assert container.restart() > 0 and statuses == [200]


def test_a_service_that_never_answers_is_given_up_on(monkeypatch):
    monkeypatch.setattr(bench, "ask", refused)
    monkeypatch.setattr(bench, "START_TIMEOUT", 0.2)
    with pytest.raises(SystemExit) as stopped:
        Container(bench.IMAGE, 5, Scripted(Running="true", OOMKilled="false", logs="the log", port="127.0.0.1:1")).run()
    assert str(stopped.value) == ("The service did not answer within 0.2 seconds of starting. "
                                  "The container is still running. Its last lines were:\nthe log")


def test_a_service_that_goes_away_halfway_stops_the_benchmark_with_the_reason(tmp_path, monkeypatch):
    docker = Scripted(image="0123456789ab", info="29.8.2 aarch64", Running="true", OOMKilled="true", logs="the log",
                      port="127.0.0.1:1", ps="0123456789ab")
    monkeypatch.setattr(bench, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(bench, "ask", lambda *args, **kwargs: (200, b"{}", 0.0))  # it starts
    monkeypatch.setattr(bench, "first_requests", refused)                          # and is gone at the first request
    with pytest.raises(SystemExit) as stopped:
        bench.main([], docker=docker)
    assert str(stopped.value) == ("The service stopped answering, so nothing was measured (nobody is listening). The container "
                                  "was stopped for needing more than the 512 MB it was given. Its last lines were:\nthe log")
    assert docker.commands[-1][0] == "rm" and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("printed, expected", [
    ("268435456\nVmHWM:\t  204800 kB", {"container": 256.0, "process": 200.0}),  # either kernel file holds bytes
    ("unknown\nVmHWM:\t  204800 kB", {"container": None, "process": 200.0}),
    ("536870912\nunknown", {"container": 512.0, "process": None}),
])
def test_peak_memory_is_read_in_megabytes(printed, expected):
    docker = Scripted(Running="true", exec=printed)
    assert Container(bench.IMAGE, 5, docker).memory() == expected
    assert docker.commands[-1] == ("exec", "loan-recourse-benchmark", "sh", "-c", bench.READ_MEMORY)


def test_the_memory_command_reads_the_newer_file_then_the_older_one(tmp_path):
    """READ_MEMORY run for real, on stand-ins for the three files it reads."""
    def read(*files: str) -> str:
        script = bench.READ_MEMORY
        for name in ("memory.peak", "memory.max_usage_in_bytes", "status"):
            path = tmp_path / name
            path.unlink(missing_ok=True)
            if name in files:
                path.write_text({"memory.peak": "111\n", "memory.max_usage_in_bytes": "222\n",
                                 "status": "Name:\tpython\nVmHWM:\t  204800 kB\nVmRSS:\t 1 kB\n"}[name])
        for real, stand_in in [("/sys/fs/cgroup/memory.peak", "memory.peak"), ("/proc/1/status", "status"),
                               ("/sys/fs/cgroup/memory/memory.max_usage_in_bytes", "memory.max_usage_in_bytes")]:
            assert real in script
            script = script.replace(real, str(tmp_path / stand_in))
        return subprocess.run(["sh", "-c", script], capture_output=True, text=True).stdout
    assert read("memory.peak", "memory.max_usage_in_bytes", "status") == "111\nVmHWM:\t  204800 kB\n"
    assert read("memory.max_usage_in_bytes", "status") == "222\nVmHWM:\t  204800 kB\n"
    assert read() == "unknown\nunknown\n"


def test_docker_stops_with_dockers_own_words(monkeypatch):
    def fails(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="Cannot connect to the Docker daemon\n")
    monkeypatch.setattr(subprocess, "run", fails)
    with pytest.raises(SystemExit) as stopped:
        bench.docker("info")
    assert str(stopped.value) == "docker info failed:\nCannot connect to the Docker daemon"

    def missing(command, **kwargs):
        raise FileNotFoundError
    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(SystemExit) as stopped:
        bench.docker("info")
    assert "docker command was not found" in str(stopped.value)

    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0, " 29.8.2 \n", ""))
    assert bench.docker("version") == "29.8.2"


def test_the_last_lines_of_a_container_include_what_it_wrote_to_its_error_stream(monkeypatch):
    """A server logs to its error stream and so does Python when it fails to start. docker logs
    passes that on as its own error stream, so reading only what it prints would miss the reason."""
    def ran(command, **kwargs):
        assert kwargs == {"capture_output": True, "text": True}
        return subprocess.CompletedProcess(command, 0, stdout="printed\n", stderr="PermissionError: [Errno 13]\n")
    monkeypatch.setattr(subprocess, "run", ran)
    assert bench.docker("logs", "--tail", "15", "some-container") == "printed\nPermissionError: [Errno 13]"
    assert bench.docker("run", "--detach", "some-image") == "printed"  # a warning from docker is not the container's id

    docker = Scripted(Running="false", OOMKilled="false", ExitCode="1", port="127.0.0.1:1")
    docker.answers["logs"] = bench.docker("logs", "--tail", "15", "some-container")
    assert Container(bench.IMAGE, 5, docker).what_happened() == (
        "The container stopped by itself with exit code 1. Its last lines were:\nprinted\nPermissionError: [Errno 13]")
    assert docker.commands[-1] == ("logs", "--tail", "15", "loan-recourse-benchmark")


def test_the_processor_has_a_name():
    assert bench.processor().strip()


# ---------------------------------------------------------------------------
# Before the restart against after it
# ---------------------------------------------------------------------------

ANSWER = {"model": PLAIN, "decision": "declined", "estimated_default_risk": 0.25, "approval_cutoff": 0.19,
          "suggestions": [{"label": "Closest", "changes": {"monthly_debt": {"from": 1900, "to": 0}},
                           "estimated_default_risk_after": 0.15, "distance": 1.7, "effort": 2.0}],
          "change_below_cutoff_found": None, "no_suggestion_proven": None, "lowest_estimated_default_risk": None}


def changed(**changes) -> bytes:
    answer = json.loads(json.dumps(ANSWER))
    for where, value in changes.items():
        if where == "after":
            answer["suggestions"][0]["estimated_default_risk_after"] = value
        elif where == "to":
            answer["suggestions"][0]["changes"]["monthly_debt"]["to"] = value
        else:
            answer[where] = value
    return json.dumps(answer).encode()


def test_numbers_are_found_wherever_they_sit():
    assert bench.numbers(ANSWER) == {
        "estimated_default_risk": 0.25, "approval_cutoff": 0.19, "suggestions.0.changes.monthly_debt.from": 1900,
        "suggestions.0.changes.monthly_debt.to": 0, "suggestions.0.estimated_default_risk_after": 0.15,
        "suggestions.0.distance": 1.7, "suggestions.0.effort": 2.0}
    assert bench.numbers({"proven": True, "found": False, "risk": 0.5}) == {"risk": 0.5}  # true and false are not numbers


def test_the_gap_between_two_answers():
    same = changed()
    assert bench.gap(same, same) == 0
    assert bench.gap(same, changed(estimated_default_risk=0.25 + 1e-12)) == pytest.approx(1e-12, rel=1e-3)
    assert bench.gap(same, changed(estimated_default_risk=0.26, after=0.18)) == pytest.approx(0.03)  # the largest one
    assert bench.gap(same, changed(to=10)) == 10
    assert bench.gap(same, changed(decision="approved")) == float("inf")
    assert bench.gap(same, changed(suggestions=[])) == float("inf")
    assert bench.gap(same, changed(lowest_estimated_default_risk=0.2)) == float("inf")  # a number where there was none
    assert bench.gap(changed(lowest_estimated_default_risk=0.2), same) == float("inf")  # and none where there was a number
    assert bench.gap(same, changed(no_suggestion_proven=False)) == float("inf")
    assert bench.gap(same, json.dumps(ANSWER, indent=1).encode()) == float("inf")  # the same answer written another way
    assert bench.gap(b"{}", b"{} ") == float("inf") and bench.gap(b"not even json", b"not even json") == 0


def requests(seconds: list, run: str = "before", raws: list | None = None) -> pd.DataFrame:
    """Made up timings: one row per (path, model, kind, seconds)."""
    rows = [dict(run=run, path=path, model=name, applicant=i, kind=kind, seconds=took,
                 raw=(raws[i] if raws else changed()))
            for i, (path, name, kind, took) in enumerate(seconds)]
    return pd.DataFrame(rows)


def test_compare_holds_each_answer_against_its_second_one():
    before = requests([("/score", PLAIN, "", 0.1), ("/recourse", PLAIN, SUGGESTIONS, 3.0), ("/recourse", RULES_MODEL, NONE, 0.2)])
    after = requests([("/score", PLAIN, "", 0.3), ("/recourse", PLAIN, SUGGESTIONS, 2.0), ("/recourse", RULES_MODEL, NONE, 0.1)],
                     run="after", raws=[changed(), changed(after=0.15 + 1e-9), changed(decision="approved")])
    compared = bench.compare(before, after)
    assert list(compared.columns) == ["path", "model", "applicant", "gap"]
    assert compared["gap"].tolist() == [0, pytest.approx(1e-9, rel=1e-3), float("inf")]
    with pytest.raises(ValueError):
        bench.compare(before, after.iloc[::-1].reset_index(drop=True))
    with pytest.raises(ValueError):
        bench.compare(before, after.iloc[:2])


# ---------------------------------------------------------------------------
# The tables
# ---------------------------------------------------------------------------

LOGISTIC, NEURAL = "logistic_regression", "neural_network"
TIMINGS = requests([
    ("/score", LOGISTIC, "", 0.10), ("/score", LOGISTIC, "", 0.30), ("/score", LOGISTIC, "", 0.11),
    ("/score", PLAIN, "", 0.104), ("/score", PLAIN, "", 0.106),
    ("/score", NEURAL, "", 1.0), ("/score", RULES_MODEL, "", 2.0),
    ("/recourse", LOGISTIC, APPROVED, 0.1), ("/recourse", LOGISTIC, SUGGESTIONS, 0.5), ("/recourse", LOGISTIC, SUGGESTIONS, 0.7),
    ("/recourse", PLAIN, SUGGESTIONS, 3.0), ("/recourse", PLAIN, SUGGESTIONS, 5.0), ("/recourse", PLAIN, NONE, 4.0),
    ("/recourse", PLAIN, NONE, 4.2), ("/recourse", PLAIN, APPROVED, 0.1),
    ("/recourse", NEURAL, NONE, 2.0),
    ("/recourse", RULES_MODEL, APPROVED, 0.2), ("/recourse", RULES_MODEL, APPROVED, 0.4),
])


def test_the_score_table():
    table = bench.score_table(TIMINGS)
    assert table.to_dict("list") == {
        "model": LABELS, "requests": [3, 2, 1, 1], "median seconds": ["0.11", "0.10", "1.00", "2.00"],
        "slowest": ["0.30", "0.11", "1.00", "2.00"]}


def test_the_recourse_table_has_a_row_per_kind_of_answer_a_model_gave():
    table = bench.recourse_table(TIMINGS)
    assert table.to_dict("list") == {
        "model": [LABELS[0], LABELS[0], LABELS[1], LABELS[1], LABELS[1], LABELS[2], LABELS[3]],
        "applicant": [APPROVED, SUGGESTIONS, APPROVED, SUGGESTIONS, NONE, NONE, APPROVED],
        "requests": [1, 2, 1, 2, 2, 1, 2],
        "median seconds": ["0.10", "0.60", "0.10", "4.00", "4.10", "2.00", "0.30"],
        "slowest": ["0.10", "0.70", "0.10", "5.00", "4.20", "2.00", "0.40"]}


def test_the_pace_table_counts_declined_applicants_only():
    table = bench.pace_table(TIMINGS)
    # plain XGBoost: 3.0, 4.0, 4.2 and 5.0 have a median of 4.1 and 60 / 4.1 is 14.6
    assert table.to_dict("list") == {
        "model": LABELS[:3], "requests": [2, 4, 1], "median seconds": ["0.60", "4.10", "2.00"],
        "answers a minute at that pace": [100, 14, 30]}


def test_the_memory_table():
    table = bench.memory_table({"before": {"container": 301.4, "process": 250.6}, "after": {"container": None, "process": 249.5}})
    assert table.to_dict("list") == {
        "peak memory in MB": ["counted by the kernel against the limit", "in use by the server process"],
        "first start": ["301", "251"], "after the restart": ["not available", "250"]}


def test_the_start_table():
    table = bench.start_table({"before": 12.94, "after": 11.06},
                              {"before": {"/score": 0.44, "/recourse": 4.56}, "after": {"/score": 0.35, "/recourse": 4.04}})
    assert table.to_dict("list") == {
        "seconds": ["from the start command to the first answer from /health",
                    "the first /score, under Gradient boosting (XGBoost)",
                    "the first /recourse, under Gradient boosting (XGBoost)"],
        "first start": ["12.94", "0.44", "4.56"], "after the restart": ["11.06", "0.35", "4.04"]}


COMPARED = pd.DataFrame({"path": ["/score", "/recourse"] * 4, "model": [LOGISTIC] * 4 + [PLAIN] * 3 + [NEURAL],
                         "applicant": range(8), "gap": [0, 0, 2e-16, 0, 0, float("inf"), 0, 3e-16]})
CHECKED_BEFORE = pd.DataFrame({"model": [LOGISTIC, LOGISTIC, PLAIN, PLAIN, PLAIN], "shown": [0.1, 0.2, 0.3, 0.4, 0.5],
                               "scored": [0.1, 0.2, 0.3, 0.4, 0.5]})
CHECKED_AFTER = CHECKED_BEFORE.assign(scored=[0.1, 0.2 + 1e-16, 0.3, 0.4, 0.5])


def test_the_restart_table():
    table = bench.restart_table(COMPARED, CHECKED_BEFORE, CHECKED_AFTER)
    assert table.to_dict("list") == {
        "model": LABELS, "answers compared": [4, 3, 1, 0], "same after the restart": [3, 2, 0, 0],
        "suggestions": [2, 3, 0, 0], "same risk from /score before the restart": [2, 3, 0, 0],
        "same risk from /score after it": [1, 3, 0, 0]}


def test_the_table_and_the_sentence_can_name_what_came_between_the_runs():
    """src/api_live.py compares the answers before and after the service slept."""
    table = bench.restart_table(COMPARED, CHECKED_BEFORE, CHECKED_AFTER, "the sleep")
    assert list(table.columns) == ["model", "answers compared", "same after the sleep", "suggestions",
                                   "same risk from /score before the sleep", "same risk from /score after it"]
    assert table.values.tolist() == bench.restart_table(COMPARED, CHECKED_BEFORE, CHECKED_AFTER).values.tolist()
    assert bench.what_differed(COMPARED.assign(gap=0.0), "the sleep") == (
        "Every answer after the sleep was byte for byte the answer before it.")
    assert bench.what_differed(COMPARED, "the sleep") == (
        "3 of the 8 answers changed across the sleep. In 2 only numbers changed, by 3.0e-16 at most. "
        "In 1 something other than a number changed, such as the decision or a suggestion.")


def test_what_differed_says_how_many_answers_changed_and_how():
    assert bench.what_differed(COMPARED.assign(gap=0.0)) == "Every answer after the restart was byte for byte the answer before it."
    assert bench.what_differed(COMPARED) == (
        "3 of the 8 answers changed across the restart. In 2 only numbers changed, by 3.0e-16 at most. "
        "In 1 something other than a number changed, such as the decision or a suggestion.")
    assert bench.what_differed(COMPARED.iloc[:4]) == (
        "1 of the 4 answers changed across the restart. In 1 only numbers changed, by 2.0e-16 at most.")
    assert bench.what_differed(COMPARED.iloc[4:7]) == (
        "1 of the 3 answers changed across the restart. "
        "In 1 something other than a number changed, such as the decision or a suggestion.")


FACTS = {"docker": "29.8.2", "architecture": "aarch64", "processor": "Apple M9", "date": "2026-12-07"}
MEMORY = {"before": {"container": 301.4, "process": 250.6}, "after": {"container": 300.0, "process": 249.5}}
STARTS = {"before": 12.94, "after": 11.06}
FIRSTS = {"before": {"/score": 0.44, "/recourse": 4.56}, "after": {"/score": 0.35, "/recourse": 4.04}}


def cells(text: str, heading: str) -> list:
    """The rows of the table under a heading of the report, read by position."""
    rows = text.split(heading + "\n")[1].split("\n## ")[0].splitlines()
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in rows if row.startswith("|")][2:]


def test_the_report():
    text = bench.report(TIMINGS, MEMORY, STARTS, FIRSTS, COMPARED, CHECKED_BEFORE, CHECKED_AFTER, FACTS, steps=26)
    assert [line for line in text.splitlines() if line.startswith("#")] == [
        "# API benchmark", "## Time for one /score", "## Time for one /recourse", "## How many searches fit in a minute",
        "## Memory", "## Starting", "## The same answers after a restart"]
    assert "0.1 CPU and 512 MB of memory with no swap" in text and "The limit was 512 MB." in text
    assert "on 2026-12-07 with 26 values per feature in the search. Machine: Apple M9. Docker 29.8.2, running aarch64" in text
    assert f"{TIMINGS['applicant'].nunique()} applicants were sent" in text
    assert text.endswith("In 1 something other than a number changed, such as the decision or a suggestion.\n")
    # every table is in the report with its numbers written as given: 4.00 stays 4.00
    tables = {"## Time for one /score": bench.score_table(TIMINGS), "## Time for one /recourse": bench.recourse_table(TIMINGS),
              "## How many searches fit in a minute": bench.pace_table(TIMINGS), "## Memory": bench.memory_table(MEMORY),
              "## Starting": bench.start_table(STARTS, FIRSTS),
              "## The same answers after a restart": bench.restart_table(COMPARED, CHECKED_BEFORE, CHECKED_AFTER)}
    for heading, table in tables.items():
        assert cells(text, heading) == table.astype(str).values.tolist()
        assert not {"nan", "None", ""} & {cell for row in cells(text, heading) for cell in row}
    assert ["Gradient boosting (XGBoost)", SUGGESTIONS, "2", "4.00", "5.00"] in cells(text, "## Time for one /recourse")


# ---------------------------------------------------------------------------
# The whole benchmark
# ---------------------------------------------------------------------------

def test_the_whole_benchmark_against_the_real_service(tmp_path, monkeypatch, capsys):
    docker = LocalDocker()
    monkeypatch.setattr(bench, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(bench, "applicants", lambda: PEOPLE)
    bench.main(["--steps", "5"], docker=docker)

    assert [path.name for path in tmp_path.iterdir()] == ["api_benchmark_5_steps.md"]  # the main report is not replaced
    text = (tmp_path / "api_benchmark_5_steps.md").read_text()
    assert "with 5 values per feature in the search" in text and "Docker 29.0.0, running aarch64 containers" in text
    assert "3 applicants were sent" in text
    assert "Every answer after the restart was byte for byte the answer before it." in text
    assert cells(text, "## Memory") == [["counted by the kernel against the limit", "256", "256"],
                                        ["in use by the server process", "200", "200"]]

    order = [arguments[0] for arguments in docker.commands if arguments[0] in ("run", "stop", "start", "exec", "rm")]
    assert order == ["run", "exec", "stop", "start", "exec", "rm"]
    assert ("--env", "SEARCH_STEPS=5") == docker.issued("run")[0][-5:-3]
    assert docker.process.poll() is not None  # nothing is left running

    people, names = len(PEOPLE), len(MODEL_NAMES)
    assert [row[:2] for row in cells(text, "## Time for one /score")] == [[label, str(2 * people)] for label in LABELS]
    assert sum(int(row[2]) for row in cells(text, "## Time for one /recourse")) == 2 * people * names
    for row in cells(text, "## The same answers after a restart"):
        assert row[1] == row[2] == str(2 * people) and row[3] == row[4] == row[5] and int(row[3]) > 0
    starting = cells(text, "## Starting")
    assert all(float(cell) > 0 for cell in starting[0][1:]) and all(float(cell) >= 0 for row in starting for cell in row[1:])
    assert "Wrote reports/api_benchmark_5_steps.md" in capsys.readouterr().out


def test_a_failure_halfway_still_removes_the_container(tmp_path, monkeypatch):
    docker = LocalDocker()
    monkeypatch.setattr(bench, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(bench, "applicants", lambda: [dict(PEOPLE[0], age=17)])  # the service refuses this one
    with pytest.raises(SystemExit) as stopped:
        bench.main(["--steps", "5"], docker=docker)
    assert "answered 422" in str(stopped.value)
    assert docker.issued("rm") and docker.process.poll() is not None and list(tmp_path.iterdir()) == []


def test_the_default_grid_writes_the_main_report(tmp_path, monkeypatch):
    """With everything that takes time replaced, so only the file name and the wiring are left."""
    monkeypatch.setattr(bench, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(bench, "ask", lambda *args, **kwargs: (200, b"{}", 0.0))
    monkeypatch.setattr(bench, "first_requests", lambda base, people: {"/score": 0.4, "/recourse": 4.0})
    def send_all(base, people, run):  # one answer is another one after the restart
        raws = [changed()] * (len(TIMINGS) - 1) + [changed() if run == "before" else changed(estimated_default_risk=0.5)]
        return TIMINGS.assign(run=run, raw=raws)
    checked = []
    monkeypatch.setattr(bench, "send_all", send_all)
    results = [CHECKED_BEFORE, CHECKED_AFTER]
    monkeypatch.setattr(bench, "check_suggestions", lambda base, people, sent: checked.append(set(sent["run"])) or results.pop(0))
    docker = Scripted(image="0123456789ab", info="29.8.2 aarch64", Running="true", port="127.0.0.1:1", exec="1048576\nunknown")
    bench.main(["--image", "another-image"], docker=docker)
    text = (tmp_path / "reports" / "api_benchmark.md").read_text()
    assert ("image", "ls", "--quiet", "another-image") in docker.commands
    assert [arguments[-1] for arguments in docker.commands if arguments[0] == "run"] == ["another-image"]
    assert checked == [{"before"}, {"before"}]  # both times the suggestions returned before the restart
    assert cells(text, "## The same answers after a restart")[0][3:] == ["2", "2", "1"]  # and both results are reported
    assert f"1 of the {len(TIMINGS)} answers changed across the restart. In 1 only numbers changed, by 2.5e-01 at most." in text
    assert cells(text, "## Time for one /score")[0] == ["Logistic regression", "6", "0.11", "0.30"]  # both runs are timed
    assert f"with {bench.STEPS} values per feature" in text
    assert [arguments for arguments in docker.commands if "SEARCH_STEPS=51" in arguments][0][0] == "run"
    assert cells(text, "## Memory") == [["counted by the kernel against the limit", "1", "1"],
                                        ["in use by the server process", "not available", "not available"]]


def test_a_grid_of_one_value_is_refused(capsys):
    docker = Scripted(image="0123456789ab")
    with pytest.raises(SystemExit):
        bench.main(["--steps", "1"], docker=docker)
    assert "--steps has to be 2 or more" in capsys.readouterr().err and docker.commands == []


# ---------------------------------------------------------------------------
# The image the benchmark measures
# ---------------------------------------------------------------------------

def lines(name: str) -> list:
    return [line.strip() for line in (ROOT / name).read_text().splitlines() if line.strip() and not line.startswith("#")]


def test_only_what_is_listed_goes_into_the_image():
    """The build starts from nothing and adds four things back, so the data folder, the reports
    and anything added to the project later stay out unless they are listed."""
    rules = lines(".dockerignore")
    assert rules[0] == "*"
    assert {rule for rule in rules if rule.startswith("!")} == {"!requirements-api.txt", "!api/", "!src/", "!models/"}
    assert all(rule.startswith("!") or rule in ("*", "**/__pycache__/") for rule in rules)


def test_the_dockerfile_copies_only_what_is_let_in_and_installs_the_servers_packages():
    dockerfile = lines("Dockerfile")
    copied = [line.split()[1] for line in dockerfile if line.startswith("COPY")]
    assert copied == ["requirements-api.txt", "api/", "src/", "models/"]
    assert all((ROOT / source).exists() and f"!{source}" in lines(".dockerignore") for source in copied)
    installs = [line for line in dockerfile if "pip install" in line]
    assert len(installs) == 1 and installs[0].endswith(" -r requirements-api.txt") and installs[0].count(" -r ") == 1
    assert dockerfile[0] == "FROM python:3.12-slim"


def test_the_image_serves_the_api_on_renders_port_as_a_plain_user():
    dockerfile = lines("Dockerfile")
    assert f"ENV PORT={bench.PORT}" in dockerfile and f"EXPOSE {bench.PORT}" in dockerfile
    assert dockerfile[-1] == 'CMD ["sh", "-c", "exec python -m uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]'
    user = [line.split()[1] for line in dockerfile if line.startswith("USER")]
    assert user == ["service"] and user[0] != "root"
    assert dockerfile.index("USER service") > max(i for i, line in enumerate(dockerfile) if line.startswith(("COPY", "RUN")))
    # that user is not the owner of the files, so they are made readable for everyone after the last of them is in
    readable = dockerfile.index("RUN chmod -R a+rX /app")
    assert readable > max(i for i, line in enumerate(dockerfile) if line.startswith("COPY") or "compileall" in line)
    assert re.search(rf"docker build -t {bench.IMAGE} \.", (ROOT / "Dockerfile").read_text())
    assert f"docker build -t {bench.IMAGE} ." in bench.__doc__
