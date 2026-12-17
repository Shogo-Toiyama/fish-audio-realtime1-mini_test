"""One call. The turn detector's events drive the Thinker and the agent's voice.

- ``turn_start``: the caller takes the floor. If the agent is answering or still audible, that is a
  barge-in: stop generating, flush playback, and keep in the history only what the caller heard.
- ``turn_end``: the caller is done. Their audio since the turn start goes to the Thinker (no
  transcription); its streamed text is split into tagged sentences, each synthesized with the
  emotion of its tag and sent for playback as soon as its first audio exists.

The session does not know the transport: an ``Output`` takes the agent's audio and events, and
the client reports how much agent audio it has played (``played``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Protocol

import aiohttp

from .audio import AGENT_RATE, CALLER_RATE, CallerAudio, wav_base64
from .clients import Speech, Thinker, TurnDetector
from .config import Settings
from .prompts import DEFAULT_PERSONA, MAX_PERSONA_CHARS, system_prompt
from .speech import DEFAULT_EMOTION, EMOTIONS, LiveText, Segment, SegmentBuilder

log = logging.getLogger("backend.session")

class Output(Protocol):
    async def audio(self, pcm: bytes) -> None:
        """Agent audio, 24 kHz mono PCM16, to be played after what was sent before."""

    async def flush(self) -> None:
        """Stop playback now and drop every queued sample."""

    async def event(self, event: dict) -> None:
        """A JSON-serializable event for the client (logs, transcript, metrics)."""


@dataclass
class Turn:
    """One exchange in the history: the caller's audio and the agent text the caller heard."""

    user_pcm: bytes
    assistant: str = ""


@dataclass
class Spoken:
    """A segment on the agent-audio timeline (ms of agent audio since the call began)."""

    segment: Segment
    start_ms: float
    end_ms: float | None = None


@dataclass
class Reply:
    number: int
    turn: Turn
    turn_end_wall: float
    task: asyncio.Task | None = None
    spoken: list[Spoken] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    generating: bool = True


class Session:
    def __init__(
        self,
        settings: Settings,
        http: aiohttp.ClientSession,
        output: Output,
        detector_factory: Callable[[], Awaitable[TurnDetector]] | None = None,
    ) -> None:
        self.settings, self.http, self.output = settings, http, output
        self.thinker = Thinker(http, settings)
        self.speech = Speech(http, settings)
        self.detector_factory = detector_factory or (lambda: TurnDetector.open(http, settings))
        self.atd: TurnDetector | None = None
        self.caller = CallerAudio()
        self.history: list[Turn] = []
        self.turn_start_ms: int | None = None
        self.reply: Reply | None = None  # generating
        self.last_reply: Reply | None = None  # most recent, possibly still audible
        self.replies = 0
        self.sent_ms = 0.0  # agent audio handed to the output
        self.played_ms = 0.0  # agent audio the client has played
        self.tick_task: asyncio.Task | None = None
        self.closed = False
        self.system_prompt = system_prompt(DEFAULT_PERSONA)

    # ----------------------------------------------------------------- lifecycle

    async def start(self) -> None:
        self.atd = await self.detector_factory()
        self.tick_task = asyncio.create_task(self._read_ticks(), name="atd-ticks")

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        await self._stop_reply()
        if self.tick_task is not None:
            self.tick_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.tick_task
        if self.atd is not None:
            await self.atd.close()

    # ------------------------------------------------------------- client input

    async def set_persona(self, persona: str) -> None:
        """Replace the persona part of the system prompt; it applies from the next reply."""
        persona = str(persona).strip()
        if len(persona) > MAX_PERSONA_CHARS:
            await self.output.event({"type": "error", "where": "prompt",
                                     "message": f"prompt too long ({len(persona)} > {MAX_PERSONA_CHARS} characters)"})
            return
        self.system_prompt = system_prompt(persona)
        await self.output.event({"type": "prompt", "persona": persona or DEFAULT_PERSONA,
                                 "chars": len(self.system_prompt)})

    async def push_audio(self, pcm: bytes) -> None:
        """Caller audio: 16 kHz mono PCM16, in order, without gaps."""
        if self.closed or not pcm:
            return
        self.caller.push(pcm)
        if self.atd is not None:
            await self.atd.send_audio(pcm)

    async def played(self, played_ms: float) -> None:
        """The client has played ``played_ms`` of agent audio in total."""
        self.played_ms = max(self.played_ms, float(played_ms))
        await self._update_playing()

    @property
    def audible(self) -> bool:
        """Agent audio that was sent and is not played yet."""
        return self.played_ms + 1.0 < self.sent_ms

    async def _update_playing(self) -> None:
        if self.atd is not None:
            await self.atd.set_playing(self.audible)

    # ---------------------------------------------------------------- turn logic

    async def _read_ticks(self) -> None:
        assert self.atd is not None
        try:
            async for tick in self.atd.ticks():
                await self.output.event(
                    {"type": "tick", "end_ms": tick.get("end_ms"), "token": tick.get("token"),
                     "p_eot": tick.get("p_eot"), "p_speak": tick.get("p_speak")}
                )
                for event in tick.get("events") or []:
                    await self._on_turn_event(event, tick)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # the call cannot go on without turn detection
            log.exception("turn detector failed")
            await self.output.event({"type": "error", "where": "atd", "message": str(exc)})

    async def _on_turn_event(self, event: dict, tick: dict) -> None:
        kind = event.get("type")
        await self.output.event({"type": "turn", "event": kind, "end_ms": tick.get("end_ms"),
                                 **{k: v for k, v in event.items() if k != "type"}})
        if kind == "turn_start":
            self.turn_start_ms = int(event.get("start_ms", tick.get("end_ms", 0)))
            if self.reply is not None or self.audible:
                await self._barge_in()
        elif kind == "turn_end":
            end_ms = int(tick.get("end_ms", self.caller.end_ms))
            start_ms = self.turn_start_ms if self.turn_start_ms is not None else end_ms - 3000
            start_ms = max(0, start_ms - self.settings.turn_audio_lead_ms)
            self.turn_start_ms = None
            pcm = self.caller.slice(start_ms, end_ms)
            if pcm:
                await self._start_reply(pcm)

    async def _barge_in(self) -> None:
        reply = self.reply or self.last_reply
        await self._stop_reply()
        heard = None
        if reply is not None:
            heard = self._heard(reply)  # before the queue is dropped: sent_ms still marks its end
            reply.turn.assistant = heard
        await self.output.flush()
        self.sent_ms = self.played_ms  # nothing of the agent is queued any more
        await self._update_playing()
        self.last_reply = None
        await self.output.event({"type": "barge_in", "reply": reply.number if reply else None, "heard": heard})

    # -------------------------------------------------------------------- reply

    async def _start_reply(self, user_pcm: bytes) -> None:
        if self.reply is not None:  # a reply that is still generating is replaced
            await self._barge_in()
        messages = self._messages(user_pcm)
        self.replies += 1
        turn = Turn(user_pcm)
        self.history.append(turn)
        reply = Reply(self.replies, turn, time.monotonic())
        reply.metrics.update(reply=reply.number, caller_audio_s=round(len(user_pcm) / 2 / CALLER_RATE, 2))
        self.reply = self.last_reply = reply
        reply.task = asyncio.create_task(self._run_reply(reply, messages), name=f"reply-{reply.number}")

    async def _stop_reply(self) -> None:
        reply, self.reply = self.reply, None
        if reply is not None and reply.task is not None and not reply.task.done():
            reply.task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await reply.task

    def _mark(self, reply: Reply, name: str) -> None:
        if name not in reply.metrics:
            reply.metrics[name] = round(1000 * (time.monotonic() - reply.turn_end_wall))

    async def _live_reply(self, reply, deltas, ws):
        cleaner = LiveText()
        display = SegmentBuilder()
        body = []
        configured = False
        start_ms = self.sent_ms

        async def forward(delta, final=False):
            nonlocal configured
            text = cleaner.feed(delta, final)
            if text and (configured or text.strip()):
                if not configured:
                    await ws.send_json({"voice": self.settings.tts_voice, "language": self.settings.tts_language,
                                        "instructions": EMOTIONS.get(cleaner.emotion),
                                        "chunk_size": self.settings.tts_chunk_size})
                    configured = True
                await ws.send_json({"type": "text", "text": text})
                body.append(text)
            segments = display.feed(delta)
            if final:
                segments.extend(display.finish())
            for segment in segments:
                self._mark(reply, "first_segment_ms")
                await self.output.event({"type": "segment", "reply": reply.number, "index": segment.index,
                                         "emotion": segment.emotion, "text": segment.text})

        async def send():
            async for delta in deltas:
                await forward(delta)
            await forward("", True)
            if not configured:
                await ws.send_json({"voice": self.settings.tts_voice, "language": self.settings.tts_language})
            await ws.send_json({"type": "end"})
            reply.metrics["finish_reason"] = self.thinker.finish_reason
            if self.thinker.usage:
                reply.metrics["usage"] = self.thinker.usage

        async def receive():
            while True:
                msg = await ws.receive(timeout=120)
                if msg.type == aiohttp.WSMsgType.BINARY:
                    self._mark(reply, "first_audio_ms")
                    await self.output.audio(msg.data)
                    self.sent_ms += len(msg.data) * 500 / AGENT_RATE
                    await self._update_playing()
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    event = json.loads(msg.data)
                    if event.get("type") == "done":
                        return
                    raise RuntimeError(event.get("message", "Unexpected TTS response"))
                else:
                    raise RuntimeError("Live TTS disconnected before completion")

        reply.metrics["tts_mode"] = "live"
        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(send())
                group.create_task(receive())
        finally:
            reply.metrics["agent_audio_s"] = round((self.sent_ms - start_ms) / 1000, 2)
        if body and self.sent_ms > start_ms:
            segment = Segment(0, cleaner.emotion or DEFAULT_EMOTION, "".join(body).strip())
            reply.spoken.append(Spoken(segment, start_ms, self.sent_ms))
            reply.turn.assistant = segment.history_text()

    async def _run_reply(self, reply: Reply, messages: list[dict]) -> None:
        await self.output.event({"type": "reply_start", "reply": reply.number,
                                 "caller_audio_s": reply.metrics["caller_audio_s"]})
        segments: asyncio.Queue[Segment | None] = asyncio.Queue()

        text_queue = asyncio.Queue(maxsize=128)
        text_ready = asyncio.Event()

        async def produce():
            async with aclosing(self.thinker.stream(messages)) as stream:
                async for delta in stream:
                    self._mark(reply, "first_text_ms")
                    await text_queue.put(delta)
                    text_ready.set()
            await text_queue.put(None)
            text_ready.set()

        async def text_deltas():
            while (delta := await text_queue.get()) is not None:
                yield delta

        async def think() -> None:
            builder = SegmentBuilder()
            try:
                async for delta in text_deltas():
                    for segment in builder.feed(delta):
                        segments.put_nowait(segment)
                for segment in builder.finish():
                    segments.put_nowait(segment)
                reply.metrics["finish_reason"] = self.thinker.finish_reason
                if self.thinker.usage:
                    reply.metrics["usage"] = self.thinker.usage
            finally:
                segments.put_nowait(None)

        async def speak() -> None:
            while (segment := await segments.get()) is not None:
                self._mark(reply, "first_segment_ms")
                spoken = Spoken(segment, start_ms=self.sent_ms)
                reply.spoken.append(spoken)
                await self.output.event({"type": "segment", "reply": reply.number, "index": segment.index,
                                         "emotion": segment.emotion, "text": segment.text})
                async for pcm in self.speech.stream(segment.text, segment.instructions):
                    self._mark(reply, "first_audio_ms")
                    await self.output.audio(pcm)
                    self.sent_ms += 1000 * len(pcm) / 2 / AGENT_RATE
                    await self._update_playing()
                spoken.end_ms = self.sent_ms
                reply.turn.assistant = " ".join(s.segment.history_text() for s in reply.spoken)

        async def synthesize():
            if self.settings.tts_live:
                # A cold Thinker can take longer than the TTS configuration timeout.
                await text_ready.wait()
                try:
                    ws = await self.speech.connect_live()
                except aiohttp.WSServerHandshakeError as exc:
                    if exc.status not in (403, 404, 405):
                        raise
                else:
                    async with ws:
                        await self._live_reply(reply, text_deltas(), ws)
                    return
            reply.metrics["tts_mode"] = "sentence"
            async with asyncio.TaskGroup() as group:
                group.create_task(think())
                group.create_task(speak())

        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(produce())
                group.create_task(synthesize())
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001 - report every failure to the client
            errors = exc.exceptions if isinstance(exc, BaseExceptionGroup) else [exc]
            while any(isinstance(e, BaseExceptionGroup) for e in errors):
                errors = [item for e in errors for item in (e.exceptions if isinstance(e, BaseExceptionGroup) else (e,))]
            message = "; ".join(f"{type(e).__name__}: {e}" for e in errors)
            log.error("reply %s failed: %s", reply.number, message)
            await self.output.event({"type": "error", "where": "reply", "reply": reply.number, "message": message})
        finally:
            reply.generating = False
            reply.metrics["total_ms"] = round(1000 * (time.monotonic() - reply.turn_end_wall))
            reply.metrics.setdefault("agent_audio_s", round(
                sum((s.end_ms or self.sent_ms) - s.start_ms for s in reply.spoken) / 1000, 2
            ))
            if self.reply is reply:
                self.reply = None
            await self.output.event({"type": "metrics", **reply.metrics})

    # ------------------------------------------------------------------ history

    def _messages(self, user_pcm: bytes) -> list[dict]:
        """System prompt, the recent history that fits the budget, then the new turn."""
        budget_s = self.settings.max_history_audio_s
        kept: list[Turn] = []
        for turn in reversed(self.history[-self.settings.max_history_turns :]):
            seconds = len(turn.user_pcm) / 2 / CALLER_RATE
            if seconds > budget_s:
                break
            budget_s -= seconds
            kept.insert(0, turn)
        messages: list[dict] = [{"role": "system", "content": self.system_prompt}]
        for turn in kept:
            messages.append(_audio_message(turn.user_pcm))
            if turn.assistant:
                messages.append({"role": "assistant", "content": turn.assistant})
        messages.append(_audio_message(user_pcm))
        return messages

    def _heard(self, reply: Reply) -> str:
        """The tagged text of ``reply`` that was played, cutting a half-played segment by its words."""
        parts: list[str] = []
        for spoken in reply.spoken:
            end = spoken.end_ms if spoken.end_ms is not None else self.sent_ms
            if end <= self.played_ms:
                parts.append(spoken.segment.history_text())
            elif spoken.start_ms < self.played_ms and end > spoken.start_ms:
                words = spoken.segment.text.split()
                share = (self.played_ms - spoken.start_ms) / (end - spoken.start_ms)
                n = int(len(words) * share)
                if n:
                    parts.append(spoken.segment.history_text(" ".join(words[:n]) + "..."))
                break
            else:
                break
        return " ".join(parts)


def _audio_message(pcm: bytes) -> dict:
    return {
        "role": "user",
        "content": [{"type": "input_audio", "input_audio": {"format": "wav", "data": wav_base64(pcm, CALLER_RATE)}}],
    }
