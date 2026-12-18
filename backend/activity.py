"""Live activity events: what the backend is doing right now, for a timeline in the browser.

Each unit of work (a reply, a Thinker request, a TTS stream, a tool run, one step of web research)
is an Activity with an id and an optional parent. It emits

    {"type": "activity", "id", "parent", "reply", "kind", "phase", "elapsed_ms", "detail"}

with phase "start", then any number of intermediate phases ("first", "reasoning", "text_end", ...),
then exactly one of "end", "error" or "cancel". Details are short summaries, never request bodies
(those carry caller audio and whole search results).

Code that runs inside a tool reaches its activity through ``current()``, so tool handlers keep the
plain ``run(args)`` signature.
"""

from __future__ import annotations

import asyncio
import itertools
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar

Emit = Callable[[dict], Awaitable[None]]
_current: ContextVar[Activity | None] = ContextVar("activity", default=None)
FINAL = ("end", "error", "cancel")


class ActivityLog:
    def __init__(self, emit: Emit | None) -> None:
        self.emit = emit
        self.ids = itertools.count(1)

    def new(self, kind: str, *, reply: int | None = None, parent: Activity | None = None) -> Activity:
        if self.emit is None:
            return NULL
        return Activity(self, next(self.ids), kind, reply if reply is not None or parent is None else parent.reply,
                        parent.id if parent is not None and parent is not NULL else None)


class Activity:
    def __init__(self, log: ActivityLog | None, id: int, kind: str, reply: int | None, parent: int | None) -> None:
        self.log, self.id, self.kind, self.reply, self.parent = log, id, kind, reply, parent
        self.started: float | None = None
        self.result: dict = {}  # detail for the final "end" event, filled in while the work runs
        self.seen: set[str] = set()
        self.done = False

    def child(self, kind: str) -> Activity:
        return self.log.new(kind, parent=self) if self.log is not None else NULL

    async def emit(self, phase: str, **detail) -> None:
        if self.log is None or self.log.emit is None or self.done:
            return
        if phase == "start":
            self.started = time.monotonic()
        event = {"type": "activity", "id": self.id, "parent": self.parent, "reply": self.reply,
                 "kind": self.kind, "phase": phase}
        if phase != "start" and self.started is not None:
            event["elapsed_ms"] = round(1000 * (time.monotonic() - self.started))
        if detail:
            event["detail"] = detail
        self.done = phase in FINAL
        try:
            await self.log.emit(event)
        except Exception:  # noqa: BLE001 - observing must never break the work itself
            pass

    async def once(self, phase: str, **detail) -> None:
        """Emit ``phase`` only the first time (for "first token", "first audio" and the like)."""
        if phase not in self.seen:
            self.seen.add(phase)
            await self.emit(phase, **detail)

    @asynccontextmanager
    async def span(self, **detail) -> AsyncIterator[Activity]:
        """Emit start, then end with ``self.result``; cancel or error when the body raises."""
        await self.emit("start", **detail)
        try:
            yield self
        except (asyncio.CancelledError, GeneratorExit):
            await self.emit("cancel", **self.result)
            raise
        except BaseException as exc:
            await self.emit("error", message=f"{type(exc).__name__}: {exc}"[:300], **self.result)
            raise
        else:
            await self.emit("end", **self.result)

    def enter(self):
        """Make this the current activity for code called from here (tool handlers)."""
        return _current.set(self)


NULL = Activity(None, 0, "", None, None)


def current() -> Activity:
    return _current.get() or NULL
