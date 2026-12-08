"""Two guards around every request: a rate limit per client and a catch for server faults
that keeps the values a caller sent out of the logs. Both are plain ASGI middleware."""
import ipaddress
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

UNNAMED = "no address named"  # what RateLimit counts a request under when the proxy's header does not name its caller


def error_response(status: int, problems: list, headers: dict | None = None) -> JSONResponse:
    """Every error the API sends: an `errors` list of objects with `field` and `message`."""
    body = {"errors": [{"field": field, "message": message} for field, message in problems]}
    return JSONResponse(body, status_code=status, headers=headers)


def counted_as(address: str) -> str | None:
    """What a caller with this address is counted under, None when the text is not one address.
    An IPv4 address is counted alone. An IPv6 address is counted together with the rest of its
    /64, because one connection usually gets that whole block and can use any address in it."""
    try:
        address = ipaddress.ip_address(address.strip())
    except ValueError:
        return None
    address = getattr(address, "ipv4_mapped", None) or address  # ::ffff:1.2.3.4 is 1.2.3.4
    return str(address) if address.version == 4 else str(ipaddress.ip_network((address, 64), strict=False))


class RateLimit:
    """At most `limit` requests per client in any `window` seconds to the given paths. A request
    over the limit gets 429 and a Retry-After header with the seconds to wait.

    Clients are told apart by the address their connection comes from. Behind a proxy every
    connection comes from the proxy, so `client_header` can name the header that proxy writes
    the caller's address into. A request that does not have that header exactly once with one
    address in it is then counted together with every other such request, because a proxy can
    connect from several addresses. Only this class reads the header. The request is passed on
    unchanged, so the server's access log still shows the connection's address and never the
    caller's.

    Only the times of each client's recent requests are kept in memory. A client that has been
    quiet for a whole window is forgotten."""

    def __init__(self, app, limit: int, window: float, paths: set, clock=time.monotonic, client_header: str = ""):
        self.app, self.limit, self.window, self.paths, self.clock = app, limit, window, paths, clock
        self.header = client_header.lower().encode("latin-1")  # header names reach the service in lower case
        self.recent = {}  # client -> times of the requests let through in the last window
        self.last_sweep = clock()

    def client(self, scope) -> str:
        """Who a request is counted under. With no header named that is the connection's address.
        With one named it is the address in that header, or UNNAMED when the request does not
        have the header exactly once with one address in it."""
        if not self.header:
            return scope["client"][0] if scope.get("client") else "unknown"
        sent = [value for name, value in scope["headers"] if name == self.header]
        return (counted_as(sent[0].decode("latin-1")) if len(sent) == 1 else None) or UNNAMED

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] not in self.paths:
            await self.app(scope, receive, send)
            return
        now = self.clock()
        times = self.recent.setdefault(self.client(scope), deque())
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
