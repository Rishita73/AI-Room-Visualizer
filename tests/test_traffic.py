"""The helpers that keep the server steady when several customers use it at once."""

import asyncio
import io
import threading

import pytest
from fastapi import HTTPException
from PIL import Image

from traffic import RateLimit, ResultCache, WorkQueue, open_image


class Visitor:
    """Stands in for a customer's request."""

    def __init__(self, address="203.0.113.7"):
        self.client = type("Client", (), {"host": address})()

    async def is_disconnected(self):
        return False


def test_sideways_phone_photos_are_turned_upright():
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90°", as phones save photos taken in portrait
    buffer = io.BytesIO()
    Image.new("RGB", (400, 300), "white").save(buffer, "JPEG", exif=exif)
    assert open_image(buffer.getvalue()).size == (300, 400)


def test_messages_name_what_was_sent():
    with pytest.raises(HTTPException) as refused:
        open_image(b"", "tile picture")
    assert refused.value.detail == "The tile picture is empty. Please choose it again."


def test_each_visitor_has_their_own_limit():
    limit = RateLimit(2, 60, "Please wait a moment.")
    limit.check(Visitor())
    limit.check(Visitor())
    with pytest.raises(HTTPException) as refused:
        limit.check(Visitor())
    assert (refused.value.status_code, refused.value.detail) == (429, "Please wait a moment.")
    limit.check(Visitor("198.51.100.9"))  # someone else is still welcome


def test_identical_requests_are_worked_out_once():
    runs = []

    async def make():
        runs.append(1)
        await asyncio.sleep(0.05)
        return "room", True

    async def scenario():
        cache = ResultCache(max_items=10)
        together = await asyncio.gather(*(cache.get("same photo", make) for _ in range(5)))
        later = await cache.get("same photo", make)
        return together, later

    together, later = asyncio.run(scenario())
    assert together == ["room"] * 5 and later == "room"
    assert len(runs) == 1


def test_results_not_worth_keeping_are_worked_out_again():
    runs = []

    async def make():
        runs.append(1)
        return "rough guess", False

    async def scenario():
        cache = ResultCache(max_items=10)
        await cache.get("photo", make)
        await cache.get("photo", make)

    asyncio.run(scenario())
    assert len(runs) == 2


def test_oldest_results_are_forgotten_first():
    async def scenario():
        cache = ResultCache(max_items=2)
        for key in ("a", "b", "c"):
            await cache.get(key, lambda key=key: asyncio.sleep(0, (key, True)))
        return list(cache._results)

    assert asyncio.run(scenario()) == ["b", "c"]


def test_a_full_queue_turns_new_work_away_politely():
    started, finish = threading.Event(), threading.Event()

    def slow_work():
        started.set()
        finish.wait(5)
        return "done"

    async def scenario():
        queue = WorkQueue(at_once=1, max_waiting=0, retry_after=5)
        first = asyncio.ensure_future(queue.run(Visitor(), slow_work))
        await asyncio.to_thread(started.wait, 5)
        try:
            with pytest.raises(HTTPException) as refused:
                await queue.run(Visitor(), lambda: "second")
        finally:
            finish.set()
        return await first, refused.value

    first, refused = asyncio.run(scenario())
    assert first == "done"
    assert refused.status_code == 503
    assert refused.headers["Retry-After"] == "5"
