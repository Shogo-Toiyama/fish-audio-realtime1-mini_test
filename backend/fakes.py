"""Local stand-ins for the three Modal services, for tests and for trying the UI at no cost.

They speak the same protocols as the real services and reject what those reject:

- ATD: ``/v1/atd/session?sr=16000`` WebSocket, one tick per 320 ms of received audio. Turns are
  found by loudness (a stand-in for the model): speech opens a turn, two quiet ticks end it.
- Thinker: ``/v1/chat/completions`` with only the fields sglang-omni's Fish Thinker accepts, the
  message rules of its frontend, and SSE deltas of a canned reply or interruption decision.
- TTS: sentence HTTP and live WebSocket streaming of 24 kHz PCM16 tones, with word marks on live.

    python -m backend.fakes            # ATD :9301, Thinker :9302, TTS :9303
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import re
import wave
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from aiohttp import WSMsgType, web

from .prompts import THINK_ROUTING_RULE
from .config import TTS_VOICES

CHUNK_MS = 320
CHUNK_SAMPLES = 16000 * CHUNK_MS // 1000
THINKER_FIELDS = {"model", "messages", "stream", "max_tokens", "temperature", "enable_thinking", "tools"}
TTS_FIELDS = {"model", "input", "voice", "language", "instructions", "response_format", "stream", "chunk_size",
              "temperature", "top_k", "top_p", "repetition_penalty", "max_new_tokens"}
SPEAKERS = {name.lower() for name in TTS_VOICES}
REPLIES = [
    "[happy] Hi there, it's great to hear from you! [neutral] What can I do for you today?",
    "[empathetic] That sounds really hard, and I'm sorry you're going through it. [calm] Take a breath, "
    "we can work through this together, one step at a time.",
    "[excited] Oh, that's fantastic news! [happy] Congratulations, you really earned it. "
    "[neutral] Tell me more about how it happened.",
]
EMOTION_PITCH = {"happy": 330.0, "excited": 392.0, "sad": 196.0, "empathetic": 220.0, "calm": 247.0,
                 "surprised": 440.0, "serious": 175.0, "whisper": 523.0}


@dataclass
class FakeState:
    thinker_requests: list[dict] = field(default_factory=list)
    tts_requests: list[dict] = field(default_factory=list)
    tts_live_configs: list[dict] = field(default_factory=list)
    stt_requests: list[dict] = field(default_factory=list)
    decision_replies: deque[str] = field(default_factory=deque)
    decision_delay_s: float = 0.0
    routing_replies: deque[str] = field(default_factory=deque)
    thinking_reply: str = "[calm] Here is the result of the reasoning."
    thinking_delay_s: float = 0.7
    thinking_stream_error: str | None = None
    tool_call_xml: str | None = None
    tool_answer: str = "[neutral] I found the answer."
    tool_after_thinking: bool = False
    tool_call_requires: str | None = None  # emit the tool call only when this text is in the system prompt
    replies: deque[str] = field(default_factory=deque)  # overrides for ordinary replies, in order
    thinking_cancelled: int = 0
    atd_sessions: int = 0
    playing_messages: list[bool] = field(default_factory=list)
    thinker_delay_s: float = 0.02  # between deltas
    tts_speed: float = 2.0  # audio seconds per wall second
    tts_word_marks: bool = True  # False: live TTS sends only "text_consumed" marks, as the real server does
    speech_threshold: float = 0.05  # RMS that counts as speech
    thinker_error: str | None = None  # when set, every chat request is rejected with this message


# --------------------------------------------------------------------------- ATD


async def atd_session(request: web.Request) -> web.StreamResponse:
    state: FakeState = request.app["state"]
    if request.query.get("sr", "16000") != "16000":
        return web.Response(status=400, text="unsupported_rate: this server takes 16 kHz PCM16 mono")
    ws = web.WebSocketResponse(heartbeat=20)
    await ws.prepare(request)
    state.atd_sessions += 1
    pcm, k = bytearray(), 0
    is_open, quiet, speech_start = False, 0, None
    async for message in ws:
        if message.type == WSMsgType.TEXT:
            control = json.loads(message.data)
            if control.get("type") == "playing":
                if not isinstance(control.get("value"), bool):
                    await ws.send_json({"type": "error", "code": "bad_request", "message": "playing needs a bool"})
                    await ws.close()
                    break
                state.playing_messages.append(control["value"])
            continue
        if message.type != WSMsgType.BINARY:
            continue
        pcm += message.data
        while len(pcm) >= 2 * CHUNK_SAMPLES:
            chunk = np.frombuffer(bytes(pcm[: 2 * CHUNK_SAMPLES]), dtype="<i2").astype(np.float32) / 32768.0
            del pcm[: 2 * CHUNK_SAMPLES]
            rms = float(np.sqrt(np.mean(chunk**2)))
            speaking = rms > state.speech_threshold
            events: list[dict] = []
            if speaking:
                if is_open and quiet:
                    events.append({"type": "resumed", "how": "model"})  # speech again after "eager"
                quiet = 0
                if not is_open:
                    is_open, speech_start = True, k * CHUNK_MS
                    events.append({"type": "turn_start", "start_ms": speech_start, "how": "taken"})
                token = "taken" if not events else "taken"
            else:
                quiet += 1
                token = "silent"
                if is_open and quiet == 1:
                    events.append({"type": "eager"})
                    token = "eager"
                elif is_open and quiet >= 2:
                    events.append({"type": "turn_end", "trigger": "model"})
                    token, is_open = "turn_end", False
            await ws.send_json({"type": "tick", "k": k, "end_ms": (k + 1) * CHUNK_MS, "raw": token, "token": token,
                                "rule": None, "p_eot": 0.9 if token in ("eager", "turn_end") else 0.05,
                                "p_speak": 0.9 if speaking else 0.05, "ms": 1.0, "events": events})
            k += 1
    return ws


async def health(_request: web.Request) -> web.Response:
    return web.json_response({"ok": True, "fake": True})


# ----------------------------------------------------------------------- Thinker


def _check_wav(data: str) -> float:
    raw = base64.b64decode(data, validate=True)
    with wave.open(io.BytesIO(raw)) as source:
        if (source.getframerate(), source.getsampwidth(), source.getnchannels()) != (16000, 2, 1):
            raise ValueError("expected up to 120 seconds of 16 kHz mono PCM16 WAV")
        frames = source.getnframes()
    if not 0 < frames <= 16000 * 120:
        raise ValueError("expected up to 120 seconds of 16 kHz mono PCM16 WAV")
    return frames / 16000


def _validate_thinker(body: dict) -> None:
    extra = set(body) - THINKER_FIELDS
    if extra:
        raise ValueError(f"Extra inputs are not permitted: {sorted(extra)}")
    messages = body.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 40:
        raise ValueError("messages must hold 1 to 40 entries")
    if not any(m.get("role") == "user" for m in messages) or any(m.get("role") == "system" for m in messages[1:]):
        raise ValueError("expected a user query and at most one leading system message")
    for m in messages:
        if m.get("role") not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"bad role {m.get('role')!r}")
        content = m.get("content")
        if isinstance(content, str):
            if "<|" in content:
                raise ValueError("unsupported reserved token or oversized chat message")
            continue
        if not content:
            raise ValueError("message content parts are empty")
        for part in content:
            if part.get("type") == "input_audio":
                if m["role"] != "user":
                    raise ValueError("only user messages accept audio")
                if part["input_audio"].get("format") != "wav":
                    raise ValueError("input_audio.format must be wav")
                _check_wav(part["input_audio"]["data"])
            elif part.get("type") != "text":
                raise ValueError(f"bad content part {part.get('type')!r}")
    if body.get("enable_thinking") is not None and type(body["enable_thinking"]) is not bool:
        raise ValueError("enable_thinking must be a boolean")
    if not 0 < int(body.get("max_tokens", 512)) <= 2048:
        raise ValueError("max_tokens must be in 1..2048")


async def chat_completions(request: web.Request) -> web.StreamResponse:
    state: FakeState = request.app["state"]
    body = await request.json()
    state.thinker_requests.append(body)
    try:
        _validate_thinker(body)
        if state.thinker_error:
            raise ValueError(state.thinker_error)
    except (ValueError, KeyError, TypeError) as exc:
        if body.get("stream"):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            error = {"error": {"message": f"Native chat request rejected: {exc}", "type": "invalid_request_error",
                               "code": 400}}
            await response.write(f"data: {json.dumps(error)}\n\ndata: [DONE]\n\n".encode())
            return response
        return web.json_response({"error": {"message": str(exc)}}, status=400)
    turn = sum(1 for m in body["messages"] if m["role"] == "user")
    text = REPLIES[(turn - 1) % len(REPLIES)]
    system = body["messages"][0].get("content")
    decision = isinstance(system, str) and "Interruption decision." in system
    thinking = body.get("enable_thinking") is True
    if thinking:
        text = state.thinking_reply
    elif decision:
        if state.decision_replies:
            text = state.decision_replies.popleft()
        elif "[resume]" in system:
            # The fake only has loudness, so a single voiced tick stands in for a backchannel.
            encoded = body["messages"][-1]["content"][0]["input_audio"]["data"]
            with wave.open(io.BytesIO(base64.b64decode(encoded))) as wav:
                pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
            if np.count_nonzero(np.abs(pcm.astype(np.int32)) > 1600) < 0.5 * 16000:
                text = "[resume]"
    elif body.get("enable_thinking") is False and isinstance(system, str) and THINK_ROUTING_RULE in system:
        if state.routing_replies:
            text = state.routing_replies.popleft()
        elif turn == 2:
            text = "[think] Let me work through that."
    elif state.replies and body["messages"][-1]["role"] != "tool":
        text = state.replies.popleft()
    tool_call = (state.tool_call_xml if body.get("tools") and not decision
                 and thinking == state.tool_after_thinking
                 and (state.tool_call_requires is None or state.tool_call_requires in (system or "")) else None)
    if tool_call:
        text = "[calm] Let me check."
    if body["messages"][-1]["role"] == "tool":
        text = state.tool_answer
    finish_reason = "length" if thinking and not text else "stop"
    if not body.get("stream"):
        return web.json_response({"choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                               "finish_reason": finish_reason}]})
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await response.prepare(request)
    try:
        if thinking:
            delta = {"choices": [{"index": 0, "delta": {"reasoning_content": "Private fake scratchpad."}}]}
            await response.write(f"data: {json.dumps(delta)}\n\n".encode())
            await asyncio.sleep(state.thinking_delay_s)
        elif decision and state.decision_delay_s:
            await asyncio.sleep(state.decision_delay_s)
        for i in range(0, len(text), 3):
            delta = {"choices": [{"index": 0, "delta": {"content": text[i : i + 3]}, "finish_reason": None}]}
            await response.write(f"data: {json.dumps(delta)}\n\n".encode())
            await asyncio.sleep(state.thinker_delay_s)
        if thinking and state.thinking_stream_error:
            error = {"error": {"message": state.thinking_stream_error}}
            await response.write(f"data: {json.dumps(error)}\n\ndata: [DONE]\n\n".encode())
            return response
        final_delta = {"fish_tool_call": tool_call} if tool_call else {}
        final = {"choices": [{"index": 0, "delta": final_delta, "finish_reason": finish_reason}],
                 "usage": {"prompt_tokens": 100, "completion_tokens": len(text) // 4, "total_tokens": 0}}
        await response.write(f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n".encode())
    except (ConnectionResetError, asyncio.CancelledError):
        if thinking:
            state.thinking_cancelled += 1
    return response


async def models(_request: web.Request) -> web.Response:
    return web.json_response({"object": "list", "data": [{"id": "fishaudio/realtime1-mini-thinker"}]})


# --------------------------------------------------------------------------- TTS


async def speech(request: web.Request) -> web.StreamResponse:
    state: FakeState = request.app["state"]
    body = await request.json()
    state.tts_requests.append(body)
    extra = set(body) - TTS_FIELDS
    if extra:
        return web.json_response({"detail": f"unexpected fields {sorted(extra)}"}, status=422)
    if not body.get("input") or str(body.get("voice", "")).lower() not in SPEAKERS:
        return web.json_response({"detail": "Unsupported speakers / empty input"}, status=422)
    if body.get("response_format", "pcm") != "pcm":
        return web.json_response({"detail": "fake supports pcm only"}, status=400)
    emotion = next((name for name in EMOTION_PITCH if name in str(body.get("instructions") or "").lower()), None)
    pitch = EMOTION_PITCH.get(emotion, 262.0)
    seconds = min(0.06 * len(body["input"]) + 0.3, int(body.get("max_new_tokens", 2048)) / 12)
    total = int(seconds * 24000)
    t = np.arange(total) / 24000
    audio = 0.2 * np.sin(2 * np.pi * pitch * t) * np.minimum(1, np.minimum(t, seconds - t) * 20)
    pcm = (audio * 32767).astype("<i2").tobytes()
    response = web.StreamResponse(headers={"Content-Type": "audio/pcm"})
    await response.prepare(request)
    step = 2 * 16000  # 0.667 s of audio per chunk, like chunk_size=8
    try:
        await asyncio.sleep(0.05)  # time to first audio
        for i in range(0, len(pcm), step):
            await response.write(pcm[i : i + step])
            await asyncio.sleep((step / 2 / 24000) / state.tts_speed)
    except (ConnectionResetError, asyncio.CancelledError):
        pass
    return response


async def transcribe(request: web.Request) -> web.Response:
    """Whisper stand-in: the text says how long the caller spoke."""
    state: FakeState = request.app["state"]
    body = await request.json()
    state.stt_requests.append(body)
    seconds = len(base64.b64decode(body["audio"])) / 2 / 16000
    return web.json_response({"text": f"I spoke for {seconds:.2f} seconds.", "audio_s": round(seconds, 2),
                              "wait_ms": 0, "ms": 5})


FAKE_WORD_SAMPLES = 4800  # 200 ms per word

async def live_speech(request: web.Request) -> web.StreamResponse:
    state: FakeState = request.app["state"]
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    pending = ""
    chars = samples = 0
    t = np.arange(FAKE_WORD_SAMPLES) / 24000
    pcm = (0.2 * np.sin(2 * np.pi * 262 * t) * np.sin(np.pi * t / 0.2) * 32767).astype("<i2").tobytes()
    try:
        config = await ws.receive_json()
        state.tts_live_configs.append(config)
        if str(config.get("voice", "")).lower() not in SPEAKERS:
            await ws.send_json({"type": "error", "message": "Unsupported voice"})
            return ws
        async for message in ws:
            msg = message.json()
            ended = msg["type"] == "end"
            pending += msg.get("text", "")
            pattern = r"\s*\S+\s*" if ended else r"\s*\S+\s+"
            while match := re.match(pattern, pending):
                chars += match.end()
                pending = pending[match.end():]
                samples += FAKE_WORD_SAMPLES
                await ws.send_bytes(pcm)
                if state.tts_word_marks:
                    await ws.send_json({"type": "mark", "text_chars": chars, "audio_samples": samples})
                else:
                    await ws.send_json({"type": "mark", "kind": "text_consumed",
                                        "text_chars": chars + len(pending), "audio_samples": samples})
                await asyncio.sleep(0.2 / state.tts_speed)
            if ended:
                await ws.send_json({"type": "done"})
                break
    except (ConnectionResetError, asyncio.CancelledError):
        pass
    return ws


# ------------------------------------------------------------------------- apps


def atd_app(state: FakeState) -> web.Application:
    app = web.Application()
    app["state"] = state
    app.add_routes([web.get("/v1/atd/session", atd_session), web.get("/health", health)])
    return app


def thinker_app(state: FakeState) -> web.Application:
    app = web.Application(client_max_size=64 << 20)
    app["state"] = state
    app.add_routes([web.post("/v1/chat/completions", chat_completions), web.get("/v1/models", models)])
    return app


def tts_app(state: FakeState) -> web.Application:
    app = web.Application()
    app["state"] = state
    app.add_routes([web.post("/v1/audio/speech", speech),
                    web.get("/v1/audio/speech/stream", live_speech), web.get("/health", health),
                    web.post("/v1/audio/transcriptions", transcribe)])
    return app


async def start_fakes(state: FakeState, host: str = "127.0.0.1", ports=(9301, 9302, 9303)) -> tuple[list, dict]:
    """Start the three fakes; return their runners and base URLs."""
    runners, urls = [], {}
    for name, factory, port in zip(("atd", "thinker", "tts"), (atd_app, thinker_app, tts_app), ports):
        runner = web.AppRunner(factory(state))
        await runner.setup()
        site = web.TCPSite(runner, host, port)
        await site.start()
        runners.append(runner)
        actual = site._server.sockets[0].getsockname()[1]  # noqa: SLF001 - resolves port 0
        urls[name] = f"http://{host}:{actual}"
    return runners, urls


async def _serve(host: str) -> None:
    runners, urls = await start_fakes(FakeState(), host)
    print("fake services:", urls)
    try:
        await asyncio.Event().wait()
    finally:
        for runner in runners:
            await runner.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--host", default="127.0.0.1")
    asyncio.run(_serve(parser.parse_args().host))


if __name__ == "__main__":
    main()
