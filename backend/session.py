"""Drive a single call from turn detection, generation and browser playback reports."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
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

PAUSE_ACK_TIMEOUT = 0.35
DECISION_TIMEOUT = 6.0
RESTART_SENTENCE_AFTER = 2.0
CONTINUATION_TTL = 30.0
TRANSCRIPT_WORD_MS = 400  # display-only estimate until TTS provides timing
WORD = re.compile(r"\S+")
SENTENCE_BREAK = re.compile(r"""[.!?…]+["'”’)\]]*\s+""")


def playback_samples(ms: float) -> int:
    return round(ms * AGENT_RATE / 1000)


class Output(Protocol):
    async def audio(self, pcm: bytes) -> None:
        """Agent audio, 24 kHz mono PCM16, to be played after what was sent before."""

    async def event(self, event: dict) -> None:
        """A JSON-serializable event for the client (logs, transcript, metrics)."""


@dataclass
class Turn:
    """One exchange in the history: the caller's audio and the agent text the caller heard."""

    user_pcm: bytes
    assistant: str = ""


@dataclass
class Spoken:
    """An utterance or sentence on the PCM timeline with optional word-end marks."""

    segment: Segment
    start_ms: float
    end_ms: float | None = None
    marks: list[tuple[float, int]] = field(default_factory=list)
    live: bool = False
    complete: bool = False

    def cut(self, played_ms: float, *, estimate: bool = False) -> int:
        """Character offset after the last rendered word, with optional display estimation."""
        if played_ms <= self.start_ms or self.end_ms is None:
            return 0
        played_ms = min(played_ms, self.end_ms)
        if self.complete and played_ms >= self.end_ms:
            return len(self.segment.text)
        if self.marks:
            offset = next((chars for ms, chars in reversed(self.marks) if ms <= played_ms), 0)
            return max((word.end() for word in WORD.finditer(self.segment.text)
                        if word.end() <= offset), default=0)
        if (self.live or not self.complete) and not estimate:
            return 0
        words = list(WORD.finditer(self.segment.text))
        elapsed = played_ms - self.start_ms
        if self.complete:
            count = int(len(words) * elapsed / (self.end_ms - self.start_ms))
        else:
            if self.live and words and words[-1].end() == len(self.segment.text):
                words.pop()  # streaming text may end in a partial word
            count = min(len(words), int(elapsed / TRANSCRIPT_WORD_MS))
        return words[count - 1].end() if count else 0

    def resume_ms(self, position: float, restart_sentence: bool) -> float:
        if not self.marks:
            if self.live:
                return position
            if not restart_sentence and self.complete:
                words = self.segment.text.split()
                if words and self.end_ms > self.start_ms:
                    word_ms = (self.end_ms - self.start_ms) / len(words)
                    return self.start_ms + int((position - self.start_ms) / word_ms) * word_ms
            return self.start_ms
        offset = self.cut(position)
        if restart_sentence:
            offset = max((m.end() for m in SENTENCE_BREAK.finditer(self.segment.text)
                          if m.start() + len(m.group().rstrip()) <= offset), default=0)
        return next((ms for ms, chars in reversed(self.marks)
                     if ms <= position and len(self.segment.text[:chars].rstrip()) <= offset), self.start_ms)


@dataclass
class Reply:
    number: int
    turn: Turn
    turn_end_wall: float
    task: asyncio.Task | None = None
    spoken: list[Spoken] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    raw_text: list[str] = field(default_factory=list)
    heard_ms: float = 0.0
    text_complete: bool = False
    transcript: str = ""


@dataclass
class Interruption:
    id: int
    reply: Reply
    started: float
    position: asyncio.Future[float]


@dataclass
class Continuation:
    text: str
    expires: float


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
        self.played_ms = 0.0  # current playback cursor, which can rewind
        self.interruption: Interruption | None = None
        self.interruption_count = 0
        self.decision: asyncio.Task | None = None
        self.continuation: Continuation | None = None
        self.transitions = asyncio.Lock()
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
        if self.tick_task is not None:
            self.tick_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.tick_task
        await self._cancel_decision()
        await self._stop_reply()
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
        if self.interruption and self.interruption.position.done():
            return  # the pause acknowledgement is the authoritative stop position
        self._set_position(played_ms)
        await self._update_playing()
        if self.last_reply:
            await self._publish_transcript(self.last_reply)

    def _set_position(self, played_ms: float) -> None:
        self.played_ms = max(self.played_ms, min(played_ms, self.sent_ms))
        if self.last_reply is not None:
            self.last_reply.heard_ms = max(self.last_reply.heard_ms, self.played_ms)

    async def paused(self, id: int, samples: int) -> None:
        interruption = self.interruption
        if interruption is not None and interruption.id == id and not interruption.position.done():
            self._set_position(samples * 1000 / AGENT_RATE)
            interruption.position.set_result(self.played_ms)
            await self._publish_transcript(interruption.reply)

    @property
    def audible(self) -> bool:
        return self.interruption is None and self.played_ms + 0.01 < self.sent_ms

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
        async with self.transitions:
            if kind == "turn_start":
                self.turn_start_ms = int(event.get("start_ms", tick.get("end_ms", 0)))
                await self._cancel_decision()
                await self._pause_reply()
            elif kind == "turn_end":
                end_ms = int(tick.get("end_ms", self.caller.end_ms))
                start_ms = self.turn_start_ms if self.turn_start_ms is not None else end_ms - 3000
                self.turn_start_ms = None
                pcm = self.caller.slice(max(0, start_ms - self.settings.turn_audio_lead_ms), end_ms)
                if not pcm:
                    return
                # Some detectors can report an end without a preceding start.
                await self._pause_reply()
                if self.continuation and time.monotonic() >= self.continuation.expires:
                    self.continuation = None
                if self.interruption or self.continuation:
                    await self._cancel_decision()
                    self.decision = asyncio.create_task(self._decide(pcm), name="interruption-decision")
                else:
                    self._start_reply(pcm)

    async def _pause_reply(self) -> None:
        if self.interruption is not None or self.last_reply is None or not (self.reply or self.audible):
            return
        self.interruption_count += 1
        self.interruption = Interruption(self.interruption_count, self.last_reply, time.monotonic(),
                                         asyncio.get_running_loop().create_future())
        await self.output.event({"type": "pause", "id": self.interruption_count, "reply": self.last_reply.number})
        await self._update_playing()

    async def _cancel_decision(self) -> None:
        task, self.decision = self.decision, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _decide(self, pcm: bytes) -> None:
        interruption = self.interruption
        continuation = self.continuation
        started = time.monotonic()
        if interruption:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(asyncio.shield(interruption.position), PAUSE_ACK_TIMEOUT)

        messages = self._messages(pcm)
        instruction = ("\n\nInterruption decision. Listen to the final caller audio."
                       " For this turn, the control replies below are exceptions to the spoken output format."
                       " A control reply contains only its marker, with no emotion tag or spoken words.")
        controls = {}
        if interruption:
            controls["[resume]"] = "resume"
            parts = self._unspoken(interruption.reply)
            instruction += (" For a backchannel or an explicit request to keep going, return only [resume]."
                            " Treat a correction or a new question as a new turn even if it is short."
                            f" The interrupted reply's unspoken text was {json.dumps(parts)}.")
        if continuation:
            controls["[continue]"] = "continue"
            instruction += (" If the caller is asking to continue the earlier saved reply, return only [continue]."
                            f" Its remaining text was {json.dumps(continuation.text)}.")
        messages[0]["content"] += instruction + " Otherwise give a normal, emotion-tagged spoken reply."

        thinker = Thinker(self.http, self.settings)
        try:
            async with aclosing(thinker.stream(messages)) as stream:
                prefix = ""
                async with asyncio.timeout(DECISION_TIMEOUT):
                    async for delta in stream:
                        prefix += delta
                        if prefix.strip() and not any(tag.startswith(prefix.strip()) for tag in controls):
                            break
                if not prefix.strip():
                    raise RuntimeError("Thinker returned no interruption decision")
                decision = controls.get(prefix.strip(), "new")
                async with self.transitions:
                    if self.decision is not asyncio.current_task() or self.closed:
                        return
                    if decision == "resume":
                        await self._resume(interruption, started)
                        return
                    if interruption:
                        await self._commit(interruption, started)
                    if decision == "continue":
                        self.continuation = None
                        self._start_reply(pcm, continuation.text, turn_end_wall=started)
                        return
                    # The existing decision request becomes the new reply. Run in this task
                    # so cancellation still closes its stream and all TTS work.
                    self.decision = None
                    reply = self._new_reply(pcm, turn_end_wall=started)
                    reply.task = asyncio.current_task()

                async def answer():
                    if prefix:
                        yield prefix
                    async for delta in stream:
                        yield delta

                await self._run_reply(reply, source=answer(), thinker=thinker)
        except Exception as exc:
            log.warning("Interruption decision failed: %s", exc)
            async with self.transitions:
                if self.decision is asyncio.current_task() and not self.closed:
                    if interruption:
                        await self._commit(interruption, started, reason="decision_error")
                    self._start_reply(pcm, turn_end_wall=started)
        finally:
            if self.decision is asyncio.current_task():
                self.decision = None

    async def _resume(self, interruption: Interruption, started: float) -> None:
        position = self.played_ms
        restart_sentence = time.monotonic() - interruption.started >= RESTART_SENTENCE_AFTER
        if interruption.position.done():
            for spoken in interruption.reply.spoken:
                if spoken.start_ms < position and (spoken.end_ms is None or position < spoken.end_ms):
                    position = spoken.resume_ms(position, restart_sentence)
                    break
        self.played_ms = position
        self.interruption = None
        now = time.monotonic()
        await self.output.event({"type": "resume", "id": interruption.id, "reply": interruption.reply.number,
                                 "samples": playback_samples(position) if interruption.position.done() else None,
                                 "paused_ms": round(1000 * (now - interruption.started)),
                                 "decision_ms": round(1000 * (now - started))})
        await self._update_playing()

    async def _commit(self, interruption: Interruption, started: float, reason: str = "new_turn") -> None:
        reply = interruption.reply
        await self._stop_reply()
        reply.turn.assistant = self._heard(reply)
        remaining = self._unspoken(reply)
        if remaining:
            self.continuation = Continuation(remaining, time.monotonic() + CONTINUATION_TTL)
        self.last_reply = None
        self.interruption = None
        self.sent_ms = self.played_ms
        await self.output.event({"type": "flush", "samples": playback_samples(self.played_ms)})
        await self._update_playing()
        now = time.monotonic()
        await self.output.event({"type": "barge_in", "id": interruption.id, "reply": reply.number,
                                 "heard": reply.turn.assistant, "reason": reason,
                                 "paused_ms": round(1000 * (now - interruption.started)),
                                 "decision_ms": round(1000 * (now - started))})

    # -------------------------------------------------------------------- reply

    def _new_reply(self, pcm: bytes, turn_end_wall: float) -> Reply:
        self.replies += 1
        turn = Turn(pcm)
        self.history.append(turn)
        reply = Reply(self.replies, turn, turn_end_wall, heard_ms=self.played_ms)
        reply.metrics.update(reply=reply.number, caller_audio_s=round(len(pcm) / 2 / CALLER_RATE, 2))
        self.reply = self.last_reply = reply
        return reply

    def _start_reply(
        self, pcm: bytes, saved_text: str | None = None, *, turn_end_wall: float | None = None,
    ) -> None:
        messages = self._messages(pcm)
        reply = self._new_reply(pcm, turn_end_wall if turn_end_wall is not None else time.monotonic())

        async def saved():
            yield saved_text

        reply.task = asyncio.create_task(
            self._run_reply(reply, messages, source=saved() if saved_text else None), name=f"reply-{reply.number}"
        )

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
        configured = False
        spoken = Spoken(Segment(0, DEFAULT_EMOTION, ""), self.sent_ms, live=True)
        reply.spoken.append(spoken)

        async def forward(delta, final=False):
            nonlocal configured
            text = cleaner.feed(delta, final)
            if text and (configured or text.strip()):
                if not configured:
                    await ws.send_json({"voice": self.settings.tts_voice, "language": self.settings.tts_language,
                                        "instructions": EMOTIONS.get(cleaner.emotion),
                                        "chunk_size": self.settings.tts_chunk_size})
                    configured = True
                spoken.segment.emotion = cleaner.emotion or DEFAULT_EMOTION
                spoken.segment.text += text
                await ws.send_json({"type": "text", "text": text})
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

        async def receive():
            while True:
                msg = await ws.receive(timeout=120)
                if msg.type == aiohttp.WSMsgType.BINARY:
                    await self._send_audio(reply, spoken, msg.data)
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    event = json.loads(msg.data)
                    if event.get("type") == "done":
                        spoken.complete = spoken.end_ms is not None
                        await self._publish_transcript(reply)
                        return
                    if event.get("type") == "mark":
                        chars = event.get("text_chars")
                        samples = event.get("audio_samples")
                        if (type(chars) is int and 0 <= chars <= len(spoken.segment.text)
                                and type(samples) is int and samples >= 0):
                            mark = (spoken.start_ms + samples * 1000 / AGENT_RATE, chars)
                            if not spoken.marks or (mark[0] >= spoken.marks[-1][0]
                                                    and mark[1] >= spoken.marks[-1][1]):
                                spoken.marks.append(mark)
                                await self._publish_transcript(reply)
                        continue
                    raise RuntimeError(event.get("message", "Unexpected TTS response"))
                else:
                    raise RuntimeError("Live TTS disconnected before completion")

        reply.metrics["tts_mode"] = "live"
        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(send())
                group.create_task(receive())
        finally:
            reply.metrics["agent_audio_s"] = round((self.sent_ms - spoken.start_ms) / 1000, 2)

    async def _send_audio(self, reply: Reply, spoken: Spoken, pcm: bytes) -> None:
        self._mark(reply, "first_audio_ms")
        self.sent_ms += len(pcm) * 500 / AGENT_RATE
        spoken.end_ms = self.sent_ms
        await self.output.audio(pcm)
        await self._update_playing()

    async def _run_reply(
        self, reply: Reply, messages: list[dict] | None = None, *,
        source: AsyncIterator[str] | None = None, thinker: Thinker | None = None,
    ) -> None:
        await self.output.event({"type": "reply_start", "reply": reply.number,
                                 "caller_audio_s": reply.metrics["caller_audio_s"]})
        segments: asyncio.Queue[Segment | None] = asyncio.Queue()

        text_queue = asyncio.Queue(maxsize=128)
        text_ready = asyncio.Event()

        async def produce():
            request = thinker if source is not None else self.thinker
            deltas = source if source is not None else request.stream(messages)
            async with aclosing(deltas) as stream:
                async for delta in stream:
                    self._mark(reply, "first_text_ms")
                    reply.raw_text.append(delta)
                    await text_queue.put(delta)
                    text_ready.set()
            reply.text_complete = True
            if request is not None:
                reply.metrics["finish_reason"] = request.finish_reason
                if request.usage:
                    reply.metrics["usage"] = request.usage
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
                    await self._send_audio(reply, spoken, pcm)
                spoken.complete = spoken.end_ms is not None
                await self._publish_transcript(reply)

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
            reply.metrics["total_ms"] = round(1000 * (time.monotonic() - reply.turn_end_wall))
            reply.metrics.setdefault("agent_audio_s", round(
                sum((s.end_ms if s.end_ms is not None else s.start_ms) - s.start_ms for s in reply.spoken) / 1000, 2
            ))
            if self.reply is reply:
                self.reply = None
            await self.output.event({"type": "metrics", **reply.metrics})

    # ------------------------------------------------------------------ history

    def _messages(self, user_pcm: bytes) -> list[dict]:
        """System prompt, the recent history that fits the budget, then the new turn."""
        if self.last_reply is not None:
            self.last_reply.turn.assistant = self._heard(self.last_reply)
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

    async def _publish_transcript(self, reply: Reply) -> None:
        if reply is not self.last_reply:
            return
        parts = []
        for spoken in reply.spoken:
            cut = spoken.cut(reply.heard_ms, estimate=True)
            if cut:
                parts.append(" ".join(spoken.segment.text[:cut].split()))
            if not spoken.complete or cut < len(spoken.segment.text.rstrip()):
                break
        text = " ".join(parts)
        # Rewind plays some words again. Keep already displayed text in place.
        if len(text) > len(reply.transcript):
            reply.transcript = text
            await self.output.event({"type": "transcript", "reply": reply.number,
                                     "emotion": reply.spoken[0].segment.emotion, "text": text})

    def _heard(self, reply: Reply) -> str:
        parts = []
        for spoken in reply.spoken:
            cut = spoken.cut(reply.heard_ms)
            if not cut:
                break
            text = " ".join(spoken.segment.text[:cut].split())
            if cut < len(spoken.segment.text.rstrip()) or not spoken.complete:
                parts.append(spoken.segment.history_text(text + "..."))
                break
            parts.append(spoken.segment.history_text(text))
        return " ".join(parts)

    def _unspoken(self, reply: Reply) -> str:
        cleaner = LiveText()
        text = cleaner.feed("".join(reply.raw_text), final=reply.text_complete)
        heard_words = sum(len(spoken.segment.text[:spoken.cut(reply.heard_ms)].split())
                          for spoken in reply.spoken)
        words = text.split()
        if not reply.text_complete and text and not text[-1].isspace() and text[-1] not in ".!?…":
            words = words[:-1]  # the last streamed word might be incomplete
        rest = " ".join(words[heard_words:])
        return f"[{cleaner.emotion or DEFAULT_EMOTION}] {rest}" if rest else ""


def _audio_message(pcm: bytes) -> dict:
    return {
        "role": "user",
        "content": [{"type": "input_audio", "input_audio": {"format": "wav", "data": wav_base64(pcm, CALLER_RATE)}}],
    }
