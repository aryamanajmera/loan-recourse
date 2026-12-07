"""Two guards around every request: a rate limit per client and a catch for server faults
that keeps the values a caller sent out of the logs. Both are plain ASGI middleware."""
import logging
import math
import time
import traceback
from collections import deque
from pathlib import Path

from fastapi.responses import JSONResponse

from src.config import ROOT as PROJECT

from .schemas import SERVER_FAULT, too_many

log = logging.getLogger("api")


def error_response(status: int, problems: list, headers: dict | None = None) -> JSONResponse:
    """Every error the API sends: an `errors` list of objects with `field` and `message`."""
    body = {"errors": [{"field": field, "message": message} for field, message in problems]}
    return JSONResponse(body, status_code=status, headers=headers)


class RateLimit:
    """At most `limit` requests per client in any `window` seconds to the given paths. A request
    over the limit gets 429 and a Retry-After header with the seconds to wait.

    Clients are told apart by address. Only the times of their recent requests are kept in
    memory. A client that has been quiet for a whole window is forgotten."""

    def __init__(self, app, limit: int, window: float, paths: set, clock=time.monotonic):
        self.app, self.limit, self.window, self.paths, self.clock = app, limit, window, paths, clock
        self.recent = {}  # client -> times of the requests let through in the last window
        self.last_sweep = clock()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] not in self.paths:
            await self.app(scope, receive, send)
            return
        now = self.clock()
        client = scope["client"][0] if scope.get("client") else "unknown"
        times = self.recent.setdefault(client, deque())
        while times and times[0] <= now - self.window:
            times.popleft()
        if len(times) >= self.limit:
            wait = max(1, math.ceil(times[0] + self.window - now))
            response = error_response(429, [(None, too_many(wait))], {"Retry-After": str(wait)})
            await response(scope, receive, send)
            return
        times.append(now)
        if now - self.last_sweep > self.window:
            self.recent = {who: when for who, when in self.recent.items() if when and when[-1] > now - self.window}
            self.last_sweep = now
        await self.app(scope, receive, send)


def log_fault(fault: BaseException, method: str, path: str) -> None:
    """Log what kind of fault happened and where: the line it happened on and the project's own
    lines that led there. The exception's own text is left out, because it can quote the values
    that caused it."""
    frames = traceback.extract_tb(fault.__traceback__)
    ours = [frame for frame in frames[:-1] if PROJECT in Path(frame.filename).parents and "site-packages" not in frame.filename]
    where = " < ".join(f"{Path(frame.filename).name}:{frame.lineno} in {frame.name}" for frame in reversed(ours + frames[-1:]))
    log.error("Server fault on %s %s: %s at %s", method, path, type(fault).__name__, where)


class CatchFaults:
    """Turn any unexpected exception into a 500 with the agreed message and log it with
    log_fault(). Nothing reaches the server's own error log, which would print the text."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def watch(message):
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, receive, watch)
        except Exception as fault:
            log_fault(fault, scope["method"], scope["path"])
            if not started:
                await error_response(500, [(None, SERVER_FAULT)])(scope, receive, send)
