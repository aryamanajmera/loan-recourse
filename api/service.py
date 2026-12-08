"""The web service: four endpoints, the checks on every request and the shape of every error.

create_app() builds it. api/main.py builds the one uvicorn runs, with settings read from
environment variables. The tests build their own, some with stand-in models.
"""
import os
import re
import threading
from dataclasses import dataclass

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.exceptions import HTTPException

from src.config import MODEL_NAMES
from src.search import STEPS, obeys_rules
from src.shared import load_meta, load_model

from .answers import recourse_answer, score_answer
from .guards import CatchFaults, RateLimit, error_response
from .schemas import (INCOME_LIMIT, MODEL_RULE, NOT_AN_OBJECT, NOT_JSON, NOT_SENT_AS_JSON, RULES,
                      RECOURSE_EXAMPLE, SERVER_FAULT, Applicant, Errors, Health, Models, Recourse, Score, required,
                      too_many, unknown)

LIMITED = {"/score", "/recourse"}  # the paths that run a model. /health and /models are never limited


@dataclass(frozen=True)
class Settings:
    allowed_origins: tuple = ()  # sites whose pages may call the API from a browser
    rate_limit: int = 30         # requests to /score and /recourse per client per window
    rate_window: float = 60.0    # seconds
    steps: int = STEPS           # values the search tries per feature
    client_header: str = ""      # the header a proxy in front of the service writes the caller's address into

    @classmethod
    def from_env(cls, env=os.environ) -> "Settings":
        """ALLOWED_ORIGINS (comma separated), RATE_LIMIT, RATE_WINDOW, SEARCH_STEPS and CLIENT_HEADER.

        CLIENT_HEADER is for a service behind a proxy, where every connection comes from the
        proxy. It names the header the proxy writes the caller's address into, such as
        CF-Connecting-IP behind Cloudflare, so that the rate limit counts callers and not the
        proxy. Requests that arrive without one address in that header then share one count. Set
        it only where the proxy sets that header on every request. Anywhere else a caller can
        write the header and pass as someone new each time."""
        settings = cls(
            allowed_origins=tuple(origin.strip() for origin in env.get("ALLOWED_ORIGINS", "").split(",") if origin.strip()),
            rate_limit=int(env.get("RATE_LIMIT", cls.rate_limit)),
            rate_window=float(env.get("RATE_WINDOW", cls.rate_window)),
            steps=int(env.get("SEARCH_STEPS", cls.steps)),
            client_header=env.get("CLIENT_HEADER", "").strip(),
        )
        if settings.rate_limit < 1 or not settings.rate_window > 0 or settings.steps < 2:
            raise ValueError("RATE_LIMIT must be at least 1, RATE_WINDOW above 0 and SEARCH_STEPS at least 2")
        if settings.client_header and not re.fullmatch(r"[A-Za-z0-9-]+", settings.client_header):
            raise ValueError("CLIENT_HEADER must be the name of one header, such as CF-Connecting-IP")
        return settings


ABOUT = """
Scores a loan applicant with one of four models trained on the public *Give Me Some Credit*
data. For a declined applicant it suggests small, allowed changes that would flip the decision.
It serves the same models and the same exhaustive search as the app.

This is a student project and should not be used to make real lending decisions or give
financial advice.

**Rules every answer follows**

- An applicant is approved when the unrounded estimated risk is below the model's cutoff and
  declined when it is equal to or above the cutoff.
- A suggestion may lower `revolving_utilization`, lower `monthly_debt` or raise `monthly_income`.
  Income may rise by at most 50% and never above $100,000 a month. Everything else is locked.
- Every suggestion brings the risk more than half a percentage point below the cutoff. That is
  the safety margin.
- The initial grid has up to {steps} values for each adjustable field and covers every combination
  of them. The search can later check values between those grid points. A field with no room to
  move has one value and a narrow range has fewer once the values are rounded. Under
  `gradient_boosting_monotone` the search stops after one check when even the best case, with all
  three fields moved as far as allowed, misses the safety margin.
- Every suggestion is scored again on its own. Applying its changes and sending them to `/score`
  with the same model gives the exact risk shown, on the same running service.
- Only `gradient_boosting_monotone` can prove that no allowed change clears the safety margin.
  Under the other three models the search can miss a change between the values it checks.
- The API uses the values the caller sends and refuses a request that breaks a rule, with every
  problem listed. It never rounds, caps or fills in a value. It never saves the values or writes
  them to logs.

**Where the API differs from the app**

The app lets income rise by 50% with no ceiling. For an income above $66,667 a month the two can
suggest different changes.

**Limits**

- The risk is a model estimate and I have not yet checked how closely those estimates match
  actual default rates.
- A suggestion shows what would change the model decision. It cannot establish that taking that
  action would reduce real risk or lead to loan approval.
- Some accepted inputs fall outside the training data, including ages 18 to 20.
- The free service can sleep when idle or restart, so the first request after a quiet period may
  take longer. Requests to `/score` and `/recourse` are limited per client.
"""

def documented(description: str, *problems) -> dict:
    """An error status on the docs page, with an example of what it sends."""
    example = {"errors": [{"field": field, "message": message} for field, message in problems]}
    return {"model": Errors, "description": description, "content": {"application/json": {"example": example}}}


ERRORS = {
    400: documented("The body is not valid JSON.", (None, NOT_JSON)),
    415: documented("The body was not sent as JSON.", (None, NOT_SENT_AS_JSON)),
    422: documented("One or more fields break their rules. Every problem is listed.",
                    ("age", RULES["age"][3]), ("late_90", required("late_90"))),
    429: documented("Too many requests. The Retry-After header gives the seconds to wait.", (None, too_many(12))),
    500: documented("The server could not complete the request.", (None, SERVER_FAULT)),
}


def problems(exc: RequestValidationError) -> tuple:
    """Turn FastAPI's account of a bad request into the status and the (field, message) pairs
    the contract asks for. Messages never quote the values sent."""
    found = exc.errors()
    if any(problem["type"] == "json_invalid" or problem["loc"] == ("body",) and problem["type"] == "missing"
           for problem in found):
        return 400, [(None, NOT_JSON)]
    if any(problem["loc"] == ("body",) for problem in found):
        # FastAPI leaves the body as bytes when the Content-Type is not JSON
        return (415, [(None, NOT_SENT_AS_JSON)]) if isinstance(exc.body, bytes) else (422, [(None, NOT_AN_OBJECT)])
    body = exc.body
    messages = []
    for field in dict.fromkeys(problem["loc"][1] for problem in found):  # in the order of the fields, unknown ones last
        if field == "model":
            messages.append((field, MODEL_RULE))
        elif field not in RULES:
            messages.append((field, unknown(field)))
        elif body.get(field) is None:
            messages.append((field, required(field)))
        else:
            messages.append((field, RULES[field][3]))
    return 422, messages


def create_app(settings: Settings = Settings(), models: dict | None = None, meta: dict | None = None) -> FastAPI:
    """The service. `models` and `meta` default to the saved ones, loaded here, so a service
    that answers has its models in memory."""
    meta = meta or load_meta()
    models = models or {name: load_model(name) for name in MODEL_NAMES}
    cutoffs = {name: float(meta["thresholds"][name]) for name in MODEL_NAMES}
    catalogue = {"models": [{"name": name, "label": label, "approval_cutoff": cutoffs[name],
                             "can_prove_no_suggestion": obeys_rules(models[name])} for name, label in MODEL_NAMES.items()]}
    one_search_at_a_time = threading.Lock()

    app = FastAPI(title="Loan recourse API", version="1.0.0", description=ABOUT.format(steps=settings.steps),
                  redoc_url=None)
    # The last one added runs first: CORS headers go on every answer, faults included
    app.add_middleware(RateLimit, limit=settings.rate_limit, window=settings.rate_window, paths=LIMITED,
                       client_header=settings.client_header)
    app.add_middleware(CatchFaults)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.allowed_origins), allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"], expose_headers=["Retry-After"])

    @app.exception_handler(RequestValidationError)
    async def bad_request(request, exc: RequestValidationError) -> JSONResponse:
        status, found = problems(exc)
        return error_response(status, found)

    @app.exception_handler(HTTPException)
    async def no_such_thing(request, exc: HTTPException) -> JSONResponse:
        if exc.status_code == 400:  # FastAPI's answer to a body that is not even text
            message = NOT_JSON
        elif exc.status_code == 404:
            message = "There is nothing at this path. The endpoints are /score, /recourse, /models and /health."
        elif exc.status_code == 405:
            message = f"{request.url.path} does not accept {request.method} requests."
        else:
            message = SERVER_FAULT
        return error_response(exc.status_code, [(None, message)], exc.headers)

    def read(applicant: Applicant) -> tuple:
        """The model's name and the applicant's values. Whole numbers come back as integers,
        which changes how they are written and never what they are."""
        values = applicant.model_dump()
        name = values.pop("model")
        return name, {field: int(value) if RULES[field][2] else value for field, value in values.items()}

    @app.post("/score", operation_id="score", summary="Score one applicant",
              responses={200: {"model": Score}, **ERRORS})
    def score(applicant: Applicant) -> JSONResponse:
        """The decision, the estimated default risk and the model's approval cutoff."""
        name, values = read(applicant)
        return JSONResponse(score_answer(name, models[name], cutoffs[name], values))

    @app.post("/recourse", operation_id="recourse", summary="Score one applicant and suggest changes",
              responses={200: {"model": Recourse}, **ERRORS})
    def recourse(applicant: Applicant) -> JSONResponse:
        """What /score returns plus up to three suggestions for a declined applicant, closest
        first: the closest, the easiest by the effort score and one that offers a different
        trade-off. When one suggestion is both the closest and the easiest it says so.

        With no suggestion the answer says three things. `change_below_cutoff_found` says whether
        the search found an allowed change that brings the risk below the approval cutoff, though
        not by the safety margin. Under `gradient_boosting_monotone` false is proven: no allowed
        change can. Under the other three models false means the search found none and a change
        between the values it checked could still work. `no_suggestion_proven` says whether the
        model proves that no allowed change clears the safety margin.
        `lowest_estimated_default_risk` is the lowest risk reached."""
        name, values = read(applicant)
        with one_search_at_a_time:
            answer = recourse_answer(name, models[name], cutoffs[name], meta, values, settings.steps, INCOME_LIMIT)
        return JSONResponse(answer)

    @app.get("/models", operation_id="models", summary="The four models", responses={200: {"model": Models}})
    async def list_models() -> JSONResponse:
        """Each model's name as a caller sends it, its label in the app, its approval cutoff and
        whether it can prove that no allowed change clears the safety margin."""
        return JSONResponse(catalogue)

    @app.get("/health", operation_id="health", summary="Is the service awake", responses={200: {"model": Health}})
    async def health() -> JSONResponse:
        """Answers as soon as the service is up. It scores nothing."""
        return JSONResponse({"status": "ok"})

    @app.get("/", include_in_schema=False)
    async def home() -> RedirectResponse:
        return RedirectResponse("/docs")

    def docs() -> dict:
        """FastAPI leaves every null out of the docs page, the nulls in the examples too. Put
        those examples back as the API sends them."""
        if app.openapi_schema is None:
            spec = FastAPI.openapi(app)
            spec["components"]["schemas"]["Recourse"]["examples"] = [RECOURSE_EXAMPLE]
            for path in LIMITED:
                for status, answer in ERRORS.items():
                    shown = spec["paths"][path]["post"]["responses"][str(status)]["content"]["application/json"]
                    shown["example"] = answer["content"]["application/json"]["example"]
        return app.openapi_schema

    app.openapi = docs
    return app
