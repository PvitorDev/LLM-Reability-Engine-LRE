import asyncio
import secrets

from fastapi import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from lre.config.settings import LRESettings
from lre.observability.operations import Operations


class RequestSizeLimitMiddleware:
    def __init__(self, app: ASGIApp, *, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        content_lengths = [
            value for name, value in scope["headers"] if name.lower() == b"content-length"
        ]
        if len(content_lengths) > 1:
            await self._reject(scope, receive, send, 400, "Invalid Content-Length")
            return
        if content_lengths:
            try:
                declared_length = int(content_lengths[0])
            except ValueError:
                await self._reject(scope, receive, send, 400, "Invalid Content-Length")
                return
            if declared_length < 0:
                await self._reject(scope, receive, send, 400, "Invalid Content-Length")
                return
            if declared_length > self.max_body_bytes:
                await self._reject(scope, receive, send, 413, "Request body too large")
                return

        received_bytes = 0

        async def limited_receive() -> Message:
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > self.max_body_bytes:
                    raise HTTPException(status_code=413, detail="Request body too large")
            return message

        await self.app(scope, limited_receive, send)

    @staticmethod
    async def _reject(
        scope: Scope,
        receive: Receive,
        send: Send,
        status_code: int,
        detail: str,
    ) -> None:
        response = JSONResponse(
            status_code=status_code,
            content={"detail": detail},
        )
        await response(scope, receive, send)


class BearerMiddleware:
    def __init__(self, app: ASGIApp, *, token: str) -> None:
        self.app = app
        self.expected = token.encode("utf-8")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = [v for k, v in scope["headers"] if k.lower() == b"authorization"]
            scheme, _, value = (headers[0] if len(headers) == 1 else b"").partition(b" ")
            if (
                scheme.lower() != b"bearer"
                or not value
                or not secrets.compare_digest(value, self.expected)
            ):
                await JSONResponse(
                    {"detail": "Authentication required"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )(scope, receive, send)
                return
        await self.app(scope, receive, send)


class AdmissionMiddleware:
    def __init__(self, app: ASGIApp, *, settings: LRESettings, operations: Operations) -> None:
        self.operations = operations
        self.app = app
        self.settings = settings
        self.waiting = 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"].removeprefix(scope.get("root_path", "")).rstrip("/")
            not in {"/generate", "/generate/stream"}
        ):
            await self.app(scope, receive, send)
            return
        semaphore: asyncio.Semaphore = scope["app"].state.lre_request_semaphore
        busy = JSONResponse({"detail": "Generation capacity exceeded"}, status_code=503)
        if semaphore.locked() and self.waiting >= self.settings.max_queued_requests:
            self.operations.emit("requests.rejected", reason="queue_full")
            await busy(scope, receive, send)
            return
        deadline = asyncio.get_running_loop().time() + self.settings.request_timeout_seconds
        queued = semaphore.locked()
        started_wait = asyncio.get_running_loop().time()
        if queued:
            self.waiting += 1
            self.operations.emit("queue.depth")
        try:
            async with asyncio.timeout(
                min(self.settings.queue_timeout_seconds, self.settings.request_timeout_seconds)
            ):
                await semaphore.acquire()
        except TimeoutError:
            admitted = False
        else:
            admitted = True
        finally:
            if queued:
                self.waiting -= 1
                self.operations.emit("queue.depth", -1)
                self.operations.emit(
                    "queue.wait.duration", asyncio.get_running_loop().time() - started_wait
                )

        if not admitted:
            self.operations.emit("requests.rejected", reason="queue_timeout")
            await busy(scope, receive, send)
            return

        started = False

        async def track(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        timer = asyncio.timeout_at(deadline)
        try:
            async with timer:
                await self.app(scope, receive, track)
        except TimeoutError:
            if not timer.expired():
                raise
            if not started:
                await JSONResponse({"detail": "Request timed out"}, status_code=504)(
                    scope, receive, send
                )
            elif scope["path"].endswith("/stream"):
                await send(
                    {
                        "type": "http.response.body",
                        "body": b'event: error\ndata: {"detail":"Request timed out"}\n\n',
                    }
                )
            else:
                raise
        finally:
            semaphore.release()
