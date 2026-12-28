"""The action API (T19): ALLOW, ALERT_USER and CANCEL over HTTP, inside the simulator's process."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from closed_loop.decisions import DecisionBody, DecisionBook, DecisionConflict, UnknownPayment


def create_app(book: DecisionBook) -> FastAPI:
    app = FastAPI(title="slAI action API")
    # Without it a web page could reach the API through DNS rebinding.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.exception_handler(RequestValidationError)
    def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Not FastAPI's handler: it echoes the input, and a NaN or a lone surrogate there turns the 422 into a 500.
        detail = [{"loc": [str(p).encode("utf-8", "replace").decode() for p in e["loc"]], "msg": e["msg"]}
                  for e in exc.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    # A plain def runs in a worker thread, so that the database does not block the event loop.
    @app.post("/actions/{action}")
    def act(action: str, body: DecisionBody) -> dict[str, str]:
        if body.topic_prefix != book.topic_prefix:
            raise HTTPException(400, f"this is run {book.topic_prefix!r}, not {body.topic_prefix!r}")
        try:
            status = book.submit(action, body)
        except UnknownPayment as exc:
            raise HTTPException(404, str(exc)) from exc
        except DecisionConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"event_id": body.event_id, "action": action, "status": status}

    return app


@contextmanager
def serve(app: FastAPI, port: int) -> Iterator[int]:
    """Serve on 127.0.0.1 in a thread; yields the real port (0 = any free one)."""
    sock = socket.create_server(("127.0.0.1", port))  # here, so that a taken port is an OSError for the caller
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=5))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    try:
        thread.start()
        while not server.started:
            if not thread.is_alive():
                raise RuntimeError("the action API did not start")
            time.sleep(0.01)
        yield sock.getsockname()[1]
    finally:
        server.should_exit = True
        thread.join(10)
        sock.close()
