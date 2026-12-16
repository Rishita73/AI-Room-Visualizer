"""
Looks after the server when several customers use it at once: queues the heavy work, remembers
recent results, limits what can be sent in, and turns bad photos away with a clear message.
"""

import asyncio
import io
import re
import time
from collections import OrderedDict
from weakref import WeakValueDictionary

from fastapi import HTTPException
from PIL import Image, ImageOps
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse

PHOTO_FORMATS = ("JPEG", "PNG", "WEBP")
MAX_PHOTO_PIXELS = 50_000_000
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_JSON_BYTES = 32 * 1024


class WorkQueue:
    """Runs heavy work on background threads, a few jobs at a time, so the server keeps answering."""

    def __init__(self, at_once: int, max_waiting: int, retry_after: int):
        self._slots = asyncio.Semaphore(at_once)
        self._max_waiting = max_waiting
        self._retry_after = retry_after
        self._waiting = 0

    async def run(self, request, work, *args):
        if self._slots.locked() and self._waiting >= self._max_waiting:
            raise HTTPException(503, "We're very busy right now. Please try again in a moment.",
                                headers={"Retry-After": str(self._retry_after)})
        await self._wait_for_turn(request)
        try:
            return await asyncio.to_thread(work, *args)
        finally:
            self._slots.release()

    async def _wait_for_turn(self, request):
        """Waits in line, but leaves it as soon as the customer has moved on to another room or tile."""
        turn = asyncio.ensure_future(self._slots.acquire())
        my_turn = False
        self._waiting += 1
        try:
            while not turn.done():
                await asyncio.wait({turn}, timeout=1)
                if await request.is_disconnected():
                    raise HTTPException(499, "The request was cancelled.")
            my_turn = True
        finally:
            self._waiting -= 1
            if not my_turn and not turn.cancel():
                self._slots.release()  # the turn came just as they left, so pass it on


class ResultCache:
    """Remembers the latest results. Identical requests arriving together share a single run."""

    def __init__(self, max_items: int):
        self._max_items = max_items
        self._results = OrderedDict()
        self._locks = WeakValueDictionary()

    async def get(self, key, make):
        """`make` is an async function returning (result, whether it is worth keeping)."""
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            if key in self._results:
                self._results.move_to_end(key)
                return self._results[key]
            result, keep = await make()
            if keep:
                self._results[key] = result
                if len(self._results) > self._max_items:
                    self._results.popitem(last=False)
            return result


class RateLimit:
    """Allows each visitor a number of requests within a time window."""

    def __init__(self, limit: int, seconds: float, message: str):
        self.limit, self.seconds, self.message = limit, seconds, message
        self._seen = {}

    def check(self, request):
        now = time.monotonic()
        visitor = request.client.host if request.client else ""
        if len(self._seen) > 5000:
            self._seen = {v: times for v, times in self._seen.items() if now - times[-1] < self.seconds}
        recent = [t for t in self._seen.get(visitor, []) if now - t < self.seconds]
        if len(recent) >= self.limit:
            wait = int(self.seconds - (now - recent[0])) + 1
            raise HTTPException(429, self.message, headers={"Retry-After": str(wait)})
        self._seen[visitor] = recent + [now]


class RequestGate:
    """
    First stop for every request: adds the page headers, keeps other websites from using the API
    through their visitors' browsers, and stops oversized uploads before they fill the disk.
    """

    def __init__(self, app, page_headers: dict, allowed_origins: re.Pattern):
        self.app = app
        self.page_headers = page_headers
        self.allowed_origins = allowed_origins

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).update(self.page_headers)
            await send(message)

        async def refuse(status, detail):
            await JSONResponse({"detail": detail}, status_code=status)(scope, receive, send_with_headers)

        if not scope["path"].startswith("/api/"):
            return await self.app(scope, receive, send_with_headers)

        headers = Headers(scope=scope)
        if headers.get("sec-fetch-site") == "cross-site" and not self.allowed_origins.fullmatch(headers.get("origin", "")):
            return await refuse(403, "This website isn't allowed to use the room visualizer.")

        is_form = headers.get("content-type", "").startswith("multipart/form-data")
        max_bytes = MAX_UPLOAD_BYTES if is_form else MAX_JSON_BYTES
        too_big = f"That upload is too large. The limit is {max_bytes // (1024 * 1024)} MB." if is_form else "That request is too large."
        declared = headers.get("content-length", "")
        if declared.isdigit() and int(declared) > max_bytes:
            return await refuse(413, too_big)

        received = 0

        async def counted_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > max_bytes:  # the declared size was missing or untrue
                raise HTTPException(413, too_big)
            return message

        await self.app(scope, counted_receive, send_with_headers)


def open_image(data: bytes, what: str = "photo", fit: int = None) -> Image.Image:
    """
    Opens an uploaded picture upright, or explains in plain words why it can't be used. `fit` is the size in
    pixels it will be shrunk to anyway, which lets huge phone photos be read at a fraction of the memory.
    """
    if not data:
        raise HTTPException(400, f"The {what} is empty. Please choose it again.")
    try:
        image = Image.open(io.BytesIO(data), formats=PHOTO_FORMATS)
    except Exception:
        raise HTTPException(400, f"This {what} couldn't be opened. Please use a JPG, PNG or WebP picture.")
    width, height = image.size
    if width * height > MAX_PHOTO_PIXELS:
        raise HTTPException(400, f"This {what} is too large ({width} × {height} pixels). Please use a smaller one.")
    try:
        if fit:
            image.draft("RGB", (fit, fit))
        # Phones often save photos sideways plus a rotation tag, so turn them upright
        return ImageOps.exif_transpose(image)
    except Exception:
        raise HTTPException(400, f"This {what} seems to be damaged. Please try another one.")
