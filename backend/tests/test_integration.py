"""End-to-end tests of the backend against the local fakes (no Modal): browser WebSocket <-> server <-> fakes."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import wave
from collections import deque

import aiohttp
import numpy as np
import pytest
from aiohttp import web

from backend.clients import stop_modal_containers
from backend.config import Settings
from backend.fakes import FakeState, start_fakes
from backend.server import make_app
from backend.tools import SEARCH_SCHEMA, Tool, ToolRegistry

PACE = Settings().tts_pace + "."  # emotions off: only the pace instruction is sent

FRAME = 320  # 20 ms at 16 kHz
RNG = np.random.default_rng(0)


def speech(seconds: float) -> bytes:
    return (RNG.normal(0, 0.25, int(16000 * seconds)).clip(-1, 1) * 32767).astype("<i2").tobytes()


def silence(seconds: float) -> bytes:
    return b"\x00\x00" * int(16000 * seconds)


def wav_seconds(b64: str) -> float:
    with wave.open(io.BytesIO(base64.b64decode(b64))) as w:
        return w.getnframes() / w.getframerate()


class Browser:
    """A scripted browser: sends caller audio, collects agent audio and events, reports playback."""

    def __init__(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        self.ws = ws
        self.events: list[dict] = []
        self.audio = bytearray()
        self.played_ms = 0.0
        self.autoplay = True  # report everything received as played at once
        self.paused = False
        self.end_ms = 0.0
        self.unreported_ms = 0.0
        self.reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        async for message in self.ws:
            if message.type == aiohttp.WSMsgType.BINARY:
                self.audio += message.data
                self.end_ms += len(message.data) / 2 / 24
                if self.autoplay and not self.paused:
                    await self.play(self.end_ms - self.played_ms)
            elif message.type == aiohttp.WSMsgType.TEXT:
                event = json.loads(message.data)
                if event["type"] == "pause":
                    self.paused = True
                    self.played_ms += self.unreported_ms
                    self.unreported_ms = 0.0
                    await self.ws.send_json({"type": "paused", "id": event["id"],
                                             "samples": round(self.played_ms * 24)})
                elif event["type"] in ("resume", "flush"):
                    self.paused = False
                    if event["samples"] is not None:
                        self.played_ms = event["samples"] / 24
                    if event["type"] == "flush":
                        self.end_ms = self.played_ms
                    elif self.autoplay:
                        await self.play(self.end_ms - self.played_ms)
                self.events.append(event)

    async def play(self, ms: float) -> None:
        assert not self.paused
        self.played_ms = min(self.end_ms, self.played_ms + ms)
        await self.ws.send_json({"type": "played", "samples": round(self.played_ms * 24)})

    async def say(self, pcm: bytes) -> None:
        for i in range(0, len(pcm), 2 * FRAME):
            await self.ws.send_bytes(pcm[i : i + 2 * FRAME])
        await asyncio.sleep(0.05)

    def of(self, kind: str, **match) -> list[dict]:
        return [e for e in self.events if e.get("type") == kind and all(e.get(k) == v for k, v in match.items())]

    async def wait_for(self, kind: str, timeout: float = 10.0, **match) -> dict:
        async def poll() -> dict:
            while not self.of(kind, **match):
                await asyncio.sleep(0.01)
            return self.of(kind, **match)[0]

        return await asyncio.wait_for(poll(), timeout)


async def call(
    scenario, tmp_path, state: FakeState | None = None, *, live: bool = False, two_pass: bool = False,
    tools_factory=None, greet: bool = False, emotions: bool = False, warmup: bool = False,
    initial_voice: str | None = None, **overrides,
) -> FakeState:
    state = state or FakeState()
    runners, urls = await start_fakes(state, ports=(0, 0, 0))
    settings = Settings(tts_live=live, thinker_two_pass=two_pass, greet_on_start=greet, tts_emotions=emotions,
                        thinker_warmup=warmup, **{"thinker_early_start": False, **overrides})
    settings.atd_url, settings.thinker_url, settings.tts_url = urls["atd"], urls["thinker"], urls["tts"]
    runner = web.AppRunner(make_app(settings, fake=True, runs=tmp_path, tools_factory=tools_factory))
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        async with aiohttp.ClientSession() as http:
            url = f"http://127.0.0.1:{port}/ws"
            if initial_voice:
                url += f"?voice={initial_voice}"
            async with http.ws_connect(url) as ws:
                browser = Browser(ws)
                await browser.wait_for("ready")
                await scenario(browser)
                await ws.close()
                browser.reader.cancel()
    finally:
        await runner.cleanup()
        for r in runners:
            await r.cleanup()
    return state


def test_one_turn(tmp_path):
    async def scenario(b: Browser) -> None:
        await b.say(silence(0.64) + speech(1.28) + silence(1.0))
        await b.wait_for("turn", event="turn_end")
        metrics = await b.wait_for("metrics", reply=1)
        assert metrics["first_audio_ms"] >= metrics["first_segment_ms"] >= metrics["first_text_ms"] >= 0
        segments = b.of("segment", reply=1)
        assert [s["emotion"] for s in segments] == ["happy", "happy"]
        assert segments[0]["text"] == "Hi there, it's great to hear from you!"
        assert len(b.audio) > 0 and len(b.audio) % 2 == 0
        assert not b.of("error")

    state = asyncio.run(call(scenario, tmp_path, emotions=True))
    (request,) = state.thinker_requests
    assert set(request) == {"model", "messages", "stream", "max_tokens", "temperature"}
    roles = [m["role"] for m in request["messages"]]
    assert roles == ["system", "user"]
    seconds = wav_seconds(request["messages"][1]["content"][0]["input_audio"]["data"])
    assert 1.2 <= seconds <= 2.4  # the turn plus its lead, not the silence before it
    first, second = state.tts_requests
    assert first["instructions"] and first["instructions"] == second["instructions"]
    assert all(r["voice"] == "Aiden" and r["max_new_tokens"] > 0 for r in state.tts_requests)
    assert True in state.playing_messages and state.playing_messages[-1] is False


def test_history_goes_to_the_next_turn(tmp_path):
    async def scenario(b: Browser) -> None:
        await b.say(silence(0.64) + speech(1.0) + silence(1.0))
        await b.wait_for("metrics", reply=1)
        await b.say(speech(1.0) + silence(1.0))
        await b.wait_for("metrics", reply=2)
        assert [s["emotion"] for s in b.of("segment", reply=2)] == ["empathetic", "empathetic"]

    state = asyncio.run(call(scenario, tmp_path, emotions=True))
    second = state.thinker_requests[1]["messages"]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
    assert second[2]["content"] == "[happy] Hi there, it's great to hear from you! What can I do for you today?"


def test_barge_in_keeps_only_what_was_heard(tmp_path):
    async def scenario(b: Browser) -> None:
        b.autoplay = False  # the agent's audio stays queued: it is still audible
        await b.say(silence(0.64) + speech(1.0) + silence(1.0))
        await b.wait_for("segment", reply=1, index=1)  # the second sentence has started
        await b.play(1200)  # the caller heard 1.2 s of the agent
        await b.say(speech(1.0))
        await b.wait_for("pause")
        assert not b.of("flush")
        await b.say(silence(1.0))
        barge = await b.wait_for("barge_in")
        assert b.of("flush")
        assert barge["heard"].startswith("[happy] Hi there")
        assert barge["heard"].endswith("...")
        b.autoplay = True
        await b.wait_for("metrics", reply=2)

    state = asyncio.run(call(scenario, tmp_path))
    second = state.thinker_requests[1]["messages"]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
    heard = second[2]["content"]
    assert heard.startswith("[happy] Hi there") and heard.endswith("...")
    assert "What can I do" not in heard


def test_live_barge_in_keeps_heard_text_without_word_marks(tmp_path):
    """The real live TTS sends only text_consumed marks. An interrupted reply must still keep what was heard,
    or the Thinker sees an empty turn and says the same reply again."""
    async def scenario(b: Browser) -> None:
        b.autoplay = False
        await b.say(silence(0.64) + speech(1.0) + silence(1.0))
        await b.wait_for("metrics", reply=1)
        await b.play(1300)
        await b.say(speech(1.0) + silence(1.0))
        barge = await b.wait_for("barge_in")
        assert barge["heard"].startswith("[happy] Hi there") and barge["heard"].endswith("...")
        assert "What can I do" not in barge["heard"]

    state = FakeState(tts_speed=8, tts_word_marks=False)
    asyncio.run(call(scenario, tmp_path, state, live=True))


def test_reply_error_is_reported(tmp_path):
    async def scenario(b: Browser) -> None:
        await b.say(silence(0.64) + speech(1.0) + silence(1.0))
        error = await b.wait_for("error", where="reply")
        assert "Thinker" in error["message"] and "context budget" in error["message"]
        await b.wait_for("metrics", reply=1)  # the reply is closed, the call goes on

    asyncio.run(call(scenario, tmp_path, FakeState(thinker_error="prompt exceeds the Fish Thinker context budget")))


def test_stop_modal_containers_filters_by_app(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/local/bin/modal" if name == "modal" else None)
    commands: list[list[str]] = []

    async def fake_run(cmd: list[str], timeout: float = 30.0):
        commands.append(cmd)
        warning = "╭─ Modal Warning ─╮\n│ [permissions] │\n╰─────────────────╯\n"
        if cmd[1:3] == ["app", "list"]:
            return 0, warning + json.dumps([
                {"app_id": "ap-target", "description": "fish-rt1-thinker"},
                {"app_id": "ap-tts", "description": "fish-rt1-tts"},
                {"app_id": "ap-old", "description": "fish-realtime1-mini-test"},
                {"app_id": "ap-other", "description": "other-app"},
            ]), ""
        if cmd[1:3] == ["container", "list"]:
            return 0, warning + json.dumps([
                {"Container ID": "ta-1", "App ID": "ap-target"},
                {"container_id": "ta-2", "app_id": "ap-target"},
                {"container_id": "ta-3", "app_id": "ap-tts"},
                {"container_id": "ta-old", "app_id": "ap-old"},
                {"container_id": "ta-other", "app_id": "ap-other"},
            ]), ""
        if cmd[1:3] == ["container", "stop"]:
            if cmd[-1] == "ta-2":
                return 1, "", "Container 'ta-2' is already stopped."
            return 0, "", ""
        raise AssertionError(f"unexpected command: {cmd}")

    settings = Settings(modal_app_names=("fish-rt1-thinker", "fish-rt1-tts", "fish-rt1-atd"))
    stopped = asyncio.run(stop_modal_containers(settings, run_cmd=fake_run))
    assert stopped == ["ta-1", "ta-2", "ta-3"]
    assert not any("--app-id" in cmd for cmd in commands)  # several apps: list all, then filter
    assert any(cmd == ["/usr/local/bin/modal", "container", "stop", "-y", "ta-1"] for cmd in commands)
    assert any(cmd == ["/usr/local/bin/modal", "container", "stop", "-y", "ta-2"] for cmd in commands)
    assert not any("ta-other" in cmd or "ta-old" in cmd for cmd in commands)


def test_api_hangup_closes_session_before_stopping_containers(tmp_path):
    async def scenario() -> None:
        runners, urls = await start_fakes(FakeState(), ports=(0, 0, 0))
        settings = Settings()
        settings.atd_url, settings.thinker_url, settings.tts_url = urls["atd"], urls["thinker"], urls["tts"]
        calls: list[dict] = []

        async def fake_stop(s: Settings) -> list[str]:
            calls.append({"active": len(app["active_sessions"]), "app_name": s.modal_app_names})
            return ["ta-a", "ta-b"]

        app = make_app(settings, fake=False, runs=tmp_path, stop_containers=fake_stop)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as http:
                async with http.ws_connect(f"http://127.0.0.1:{port}/ws") as ws:
                    browser = Browser(ws)
                    await browser.wait_for("ready")
                    for name in ("thinker", "tts"):  # the ATD counts as up once the session opened
                        async with http.post(f"http://127.0.0.1:{port}/api/wake/{name}") as resp:
                            assert (await resp.json())["ok"]
                    async with http.post(f"http://127.0.0.1:{port}/api/hangup") as resp:
                        data = await resp.json()
                    assert resp.status == 200
                    assert data == {"ok": True, "stopped": ["ta-a", "ta-b"]}
                    assert calls == [{"active": 0, "app_name": ("fish-realtime1-mini-test", "fish-rt1-tts", "fish-rt1-atd")}]
                    browser.reader.cancel()
        finally:
            await runner.cleanup()
            for r in runners:
                await r.cleanup()

    asyncio.run(scenario())


def test_api_hangup_keeps_containers_that_are_still_starting(tmp_path):
    """A service that has not answered its start-up check may be creating its snapshot: stop nothing."""

    async def scenario() -> None:
        runners, urls = await start_fakes(FakeState(), ports=(0, 0, 0))
        settings = Settings()
        settings.atd_url, settings.thinker_url, settings.tts_url = urls["atd"], urls["thinker"], urls["tts"]
        settings.thinker_url = "http://127.0.0.1:9"  # nothing listens: the Thinker never answers
        called = False

        async def fake_stop(_s: Settings) -> list[str]:
            nonlocal called
            called = True
            return ["ta-should-not-run"]

        app = make_app(settings, fake=False, runs=tmp_path, stop_containers=fake_stop)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        try:
            async with aiohttp.ClientSession() as http:
                for name in ("atd", "tts"):
                    async with http.post(f"{base}/api/wake/{name}") as resp:
                        assert (await resp.json())["ok"]
                async with http.post(f"{base}/api/wake/thinker") as resp:
                    assert not (await resp.json())["ok"]
                async with http.post(f"{base}/api/hangup") as resp:
                    data = await resp.json()
                assert data == {"ok": True, "stopped": [], "skipped": True, "not_ready": ["thinker"]}
                assert not called

                # Once the Thinker answers too, hang-up stops the containers.
                app["settings"].thinker_url = urls["thinker"]
                async with http.post(f"{base}/api/wake/thinker") as resp:
                    assert (await resp.json())["ok"]
                async with http.post(f"{base}/api/hangup") as resp:
                    data = await resp.json()
                assert data == {"ok": True, "stopped": ["ta-should-not-run"]}
                assert called
        finally:
            await runner.cleanup()
            for r in runners:
                await r.cleanup()

    asyncio.run(scenario())


def test_api_hangup_skips_modal_in_fake_mode(tmp_path):
    async def scenario() -> None:
        called = False

        async def fake_stop(_s: Settings) -> list[str]:
            nonlocal called
            called = True
            return ["ta-should-not-run"]

        app = make_app(Settings(), fake=True, runs=tmp_path, stop_containers=fake_stop)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as http:
                async with http.post(f"http://127.0.0.1:{port}/api/hangup") as resp:
                    data = await resp.json()
                assert resp.status == 200
                assert data == {"ok": True, "fake": True, "stopped": []}
                assert not called
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_live_tts_receives_text_before_sentence_end(tmp_path, monkeypatch):
    from backend import fakes

    requests = []

    async def live(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        config = await ws.receive_json()
        pieces = []
        requests.append((config, pieces))
        while True:
            msg = await ws.receive_json()
            if msg["type"] == "end":
                break
            pieces.append(msg["text"])
            await ws.send_bytes(bytes(960))
        await ws.send_json({"type": "done"})
        await ws.close()
        return ws

    def app(state):
        service = web.Application()
        service.router.add_get("/v1/audio/speech/stream", live)
        return service

    monkeypatch.setattr(fakes, "tts_app", app)

    async def scenario(browser):
        await browser.say(silence(0.64) + speech(1.28) + silence(1.0))
        metrics = await browser.wait_for("metrics", reply=1)
        assert metrics["tts_mode"] == "live"
        assert metrics["first_audio_ms"] < metrics["first_segment_ms"]
        assert len(browser.audio) > 0
        assert not browser.of("error")

    state = asyncio.run(call(scenario, tmp_path, live=True))
    (request,) = requests
    config, pieces = request
    assert config["voice"] == "Aiden" and config["instructions"] == PACE
    assert "".join(pieces).split() == "Hi there, it's great to hear from you! What can I do for you today?".split()
    assert not state.tts_requests


def test_prompt_presets_and_switch(tmp_path):
    from backend.prompts import DEFAULT_PERSONA, OUTPUT_RULES, PRESETS

    async def scenario(b: Browser) -> None:
        await b.say(silence(0.64) + speech(1.0) + silence(1.0))
        await b.wait_for("metrics", reply=1)
        await b.ws.send_str(json.dumps({"type": "prompt", "persona": "You are a pirate tutor."}))
        await b.wait_for("prompt")
        await b.ws.send_str(json.dumps({"type": "prompt", "persona": "x" * 9000}))
        await b.wait_for("error", where="prompt")
        await b.say(speech(1.0) + silence(1.0))
        await b.wait_for("metrics", reply=2)

    state = asyncio.run(call(scenario, tmp_path))
    first = state.thinker_requests[0]["messages"][0]["content"]
    second = state.thinker_requests[1]["messages"][0]["content"]
    assert first.startswith(DEFAULT_PERSONA + "\n\n" + OUTPUT_RULES + "\n\n")
    # the too-long prompt was refused
    assert second.startswith("You are a pirate tutor.\n\n" + OUTPUT_RULES + "\n\n")
    assert "Today is " in first and "cannot browse the web" in first  # the fake app has no tools
    assert PRESETS[0]["id"] == "expert" and PRESETS[0]["persona"] == DEFAULT_PERSONA


@pytest.mark.parametrize("live", [False, True])
def test_voice_selection_applies_to_greeting_and_subsequent_replies(tmp_path, live):
    state = FakeState(tts_speed=8)
    requests = state.tts_live_configs if live else state.tts_requests

    async def scenario(b):
        assert (await b.wait_for("ready"))["voice"] == "Ryan"
        await b.wait_for("segment", reply=1)  # the greeting has already started
        await b.ws.send_json({"type": "voice", "voice": "Aiden"})
        await b.wait_for("voice", voice="Aiden")
        await b.ws.send_json({"type": "voice", "voice": "invalid"})
        await b.wait_for("error", where="voice")
        await b.wait_for("metrics", reply=1)
        assert requests and all(r["voice"] == "Ryan" for r in requests)
        previous_count = len(requests)
        await b.say(speech(1.0) + silence(1.0))
        await b.wait_for("metrics", reply=2)
        assert requests[previous_count:] and all(r["voice"] == "Aiden" for r in requests[previous_count:])

    asyncio.run(call(scenario, tmp_path, state, live=live, greet=True, initial_voice="Ryan"))


def test_prompts_endpoint(tmp_path):
    async def run() -> dict:
        runner = web.AppRunner(make_app(Settings(), fake=True, runs=tmp_path))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as http:
                async with http.get(f"http://127.0.0.1:{port}/api/prompts") as resp:
                    return await resp.json()
        finally:
            await runner.cleanup()

    data = asyncio.run(run())
    assert [p["id"] for p in data["presets"]] == ["expert", "casual"]
    assert "speech engine" in data["output_rules"] and data["max_chars"] == 8000


def test_live_interruption_uses_ack_before_synthesis_finishes(tmp_path):
    async def scenario(b: Browser) -> None:
        b.autoplay = False
        await b.say(speech(0.96) + silence(0.64))
        async with asyncio.timeout(3):
            while b.end_ms < 600:
                await asyncio.sleep(0.01)
        assert not b.of("metrics", reply=1)
        await b.play(150)
        b.unreported_ms = 300  # the worklet renders to 450 ms before applying pause
        await b.say(speech(0.32) + silence(0.64))
        event = await b.wait_for("barge_in", reply=1)
        assert event["heard"] == "[happy] Hi there,..."
        assert b.of("flush")[0]["samples"] == 450 * 24
        assert not b.of("resume")
        assert not b.of("error")

    # A short correction commits even though the fake backchannel heuristic would resume it.
    state = FakeState(thinker_delay_s=0.06, tts_speed=8,
                      decision_replies=deque(["[calm] I understand the correction."]))
    state = asyncio.run(call(scenario, tmp_path, state, live=True))
    assert state.thinker_requests[1]["messages"][2]["content"] == "[happy] Hi there,..."
    assert len(state.thinker_requests) == 2


def test_two_backchannels_reuse_live_audio_and_exclude_caller_audio(tmp_path):
    async def scenario(b: Browser) -> None:
        b.autoplay = False
        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("metrics", reply=1)
        await b.play(450)
        await b.say(speech(0.32) + silence(0.64))
        first = await b.wait_for("resume", id=1)
        assert first["samples"] == 400 * 24
        await b.play(275)
        await b.say(speech(0.32) + silence(0.64))
        second = await b.wait_for("resume", id=2)
        assert second["samples"] == 600 * 24
        assert not b.of("flush")
        assert len(b.of("reply_start")) == 1
        await b.play(b.end_ms - b.played_ms)
        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("metrics", reply=2)

    state = asyncio.run(call(scenario, tmp_path, FakeState(tts_speed=8), live=True))
    assert len(state.thinker_requests) == 4
    final = state.thinker_requests[-1]["messages"]
    assert [msg["role"] for msg in final] == ["system", "user", "assistant", "user"]
    assert final[2]["content"] == "[happy] Hi there, it's great to hear from you! What can I do for you today?"


def test_repeated_barge_in_drops_in_flight_decision(tmp_path):
    async def scenario(b: Browser):
        b.autoplay = False
        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("metrics", reply=1)
        await b.play(450)
        await b.say(speech(0.32) + silence(0.64))
        async with asyncio.timeout(3):
            while len(state.thinker_requests) < 2:
                await asyncio.sleep(0.01)
        await b.say(speech(0.32))
        await asyncio.sleep(state.decision_delay_s + 0.1)
        assert len(b.of("pause")) == 1
        assert not b.of("resume") and not b.of("flush")
        await b.say(silence(0.64))
        await b.wait_for("resume", id=1)
        assert not b.of("barge_in")
        assert len(b.of("reply_start")) == 1
        await asyncio.sleep(0.1)
        decisions = [e["id"] for e in b.of("activity", phase="start")
                     if e["kind"] == "thinker" and e["detail"]["purpose"] == "decision"]
        assert len(decisions) == 2
        assert b.of("activity", id=decisions[0], phase="cancel")  # the stale decision was dropped
        assert b.of("activity", id=decisions[1], phase="end")

    state = FakeState(decision_delay_s=0.25, thinker_delay_s=0.005, tts_speed=8,
                      decision_replies=deque(["[calm] This decision is stale.", "[resume]"]))
    asyncio.run(call(scenario, tmp_path, state, live=True))
    assert len(state.thinker_requests) == 3


def test_resume_while_waiting_for_first_audio(tmp_path):
    async def scenario(b: Browser):
        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("reply_start", reply=1)
        assert not b.audio
        await b.say(speech(0.32) + silence(0.64))
        resumed = await b.wait_for("resume", id=1)
        assert resumed["samples"] == 0
        metrics = await b.wait_for("metrics", reply=1)
        assert metrics["first_audio_ms"] > 0
        assert len(b.of("reply_start")) == 1

    state = asyncio.run(call(scenario, tmp_path, FakeState(thinker_delay_s=0.035, tts_speed=8), live=True))
    assert len(state.thinker_requests) == 2


def test_go_on_replays_saved_remainder_without_regenerating(tmp_path):
    async def scenario(b: Browser):
        b.autoplay = False
        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("metrics", reply=1)
        await b.play(450)
        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("barge_in", reply=1)
        await b.wait_for("metrics", reply=2)
        await b.play(b.end_ms - b.played_ms)
        await b.say(speech(0.32) + silence(0.64))
        await b.wait_for("metrics", reply=3)
        assert b.of("segment", reply=3)[0]["text"] == "it's great to hear from you!"
        assert not b.of("error")

    state = asyncio.run(call(scenario, tmp_path, FakeState(tts_speed=8, decision_replies=deque([
        "[calm] Of course.", "[continue]",
    ])), live=True))
    assert len(state.thinker_requests) == 3


def test_sentence_restart_preserves_heard_history_after_rewinding(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.session.RESTART_SENTENCE_AFTER", 0)

    async def scenario(b: Browser):
        b.autoplay = False
        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("metrics", reply=1)
        await b.play(2050)
        await b.say(speech(0.32) + silence(0.64))
        resumed = await b.wait_for("resume", id=1)
        assert resumed["samples"] == 1600 * 24
        await b.play(100)
        await b.say(speech(0.96) + silence(0.64))
        barge = await b.wait_for("barge_in", id=2)
        assert barge["heard"] == "[happy] Hi there, it's great to hear from you! What can..."

    state = FakeState(tts_speed=8, decision_replies=deque(["[resume]", "[calm] Understood."]))
    asyncio.run(call(scenario, tmp_path, state, live=True))


def test_transcript_follows_playback_and_freezes_on_interruption(tmp_path):
    async def scenario(b: Browser):
        b.autoplay = False
        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("metrics", reply=1)
        assert b.of("segment", reply=1)
        assert not b.of("transcript", reply=1)  # generated and buffered, but not played
        await b.play(210)
        await b.wait_for("transcript", reply=1, text="Hi")
        await b.play(215)
        await b.wait_for("transcript", reply=1, text="Hi there,")
        await b.say(speech(0.32) + silence(0.64))
        await b.wait_for("resume", id=1)
        assert [e["text"] for e in b.of("transcript", reply=1)] == ["Hi", "Hi there,"]
        await b.play(230)
        await b.wait_for("transcript", reply=1, text="Hi there, it's")
        await b.say(speech(0.96) + silence(0.64))
        interrupted = await b.wait_for("barge_in", reply=1)
        assert interrupted["heard"] == "[happy] Hi there, it's..."
        await b.wait_for("metrics", reply=2)
        assert [e["text"] for e in b.of("transcript", reply=1)] == ["Hi", "Hi there,", "Hi there, it's"]
        await b.play(b.end_ms - b.played_ms)
        await b.wait_for("transcript", reply=2, text="Okay.")

    state = FakeState(tts_speed=8, decision_replies=deque(["[resume]", "[neutral] Okay."]))
    asyncio.run(call(scenario, tmp_path, state, live=True))


def test_thinking_routes_only_when_requested_and_plays_preamble_before_answer(tmp_path):
    state = FakeState(tts_speed=8, thinker_delay_s=0.005, thinking_delay_s=0.4)

    async def scenario(b: Browser):
        await b.say(speech(0.96) + silence(0.64))
        direct = await b.wait_for("metrics", reply=1)
        assert not direct["routed_to_think"]
        assert [r["enable_thinking"] for r in state.thinker_requests] == [False]

        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("transcript", reply=2, text="Let me work through that.")
        metrics = await b.wait_for("metrics", reply=2)
        playback = await b.wait_for("thinking_playback", reply=2)
        segments = b.of("segment", reply=2)
        assert [(e["index"], e["text"]) for e in segments] == [
            (0, "Let me work through that."), (1, "Here is the result of the reasoning."),
        ]
        assert metrics["routed_to_think"] and metrics["thinking_ms"] >= 300
        assert metrics["preamble_first_audio_ms"] < metrics["answer_first_audio_ms"]
        assert metrics["usage"] and metrics["thinking_usage"]
        assert playback["preamble_playback_ms"] < playback["answer_playback_ms"]
        assert playback["answer_gap_ms"] > 0

        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("metrics", reply=3)
        assert not b.of("error")

    # The previous turn stays audio in the first pass, so the lighter second pass has something to replace.
    asyncio.run(call(scenario, tmp_path, state, live=True, two_pass=True, history_audio_turns=1))
    normal, route, thought, followup = state.thinker_requests
    assert [r["enable_thinking"] for r in (normal, route, thought, followup)] == [False, False, True, False]
    assert thought["max_tokens"] > route["max_tokens"]
    # The second upload sends the earlier turn as its transcript; this turn stays audio.
    assert isinstance(route["messages"][1]["content"], list)
    assert thought["messages"][1]["role"] == "user" and thought["messages"][1]["content"].startswith("I spoke for ")
    assert thought["messages"][2:] == route["messages"][2:]
    assert isinstance(thought["messages"][-1]["content"], list)
    assert "Let me work through that." in thought["messages"][0]["content"]
    assert "Start with [think]" not in thought["messages"][0]["content"]
    assert {"role": "assistant", "content": "[neutral] Let me work through that. Here is the result of the reasoning."} in (
        followup["messages"]
    )


def test_thinking_without_speakable_output_has_spoken_fallback(tmp_path):
    state = FakeState(tts_speed=12, thinker_delay_s=0.002, thinking_delay_s=0,
                      routing_replies=deque(["[think] Let me check."]), thinking_reply="")

    async def scenario(b: Browser):
        await b.say(speech(0.96) + silence(0.64))
        metrics = await b.wait_for("metrics", reply=1)
        assert metrics["thinking_failed"] and metrics["thinking_finish_reason"] == "length"
        assert [e["text"] for e in b.of("segment", reply=1)] == [
            "Let me check.", "I couldn't work that out this time.",
        ]
        await b.wait_for("transcript", reply=1, text="Let me check. I couldn't work that out this time.")
        assert not b.of("error")

    asyncio.run(call(scenario, tmp_path, state, two_pass=True))
    assert [r["enable_thinking"] for r in state.thinker_requests] == [False, True]
    assert [r["input"] for r in state.tts_requests] == ["Let me check.", "I couldn't work that out this time."]


def test_thinking_backchannels_reuse_pending_answer(tmp_path):
    state = FakeState(tts_speed=8, thinker_delay_s=0.004, thinking_delay_s=0.8,
                      routing_replies=deque(["[think] Let me work through that."]),
                      decision_replies=deque(["[resume]", "[resume]"]))

    async def scenario(b: Browser):
        b.autoplay = False
        await b.say(speech(0.96) + silence(0.64))
        async with asyncio.timeout(3):
            while b.end_ms < 400:
                await asyncio.sleep(0.01)
        await b.play(240)
        await b.say(speech(0.32) + silence(0.64))
        await b.wait_for("resume", id=1)
        await b.play(b.end_ms - b.played_ms)
        await b.say(speech(0.32) + silence(0.64))
        await b.wait_for("resume", id=2)
        assert not b.of("segment", reply=1, index=1)
        b.autoplay = True
        await b.wait_for("metrics", reply=1)
        assert len(b.of("reply_start")) == 1
        assert not b.of("flush")

    asyncio.run(call(scenario, tmp_path, state, live=True, two_pass=True))
    assert [r["enable_thinking"] for r in state.thinker_requests] == [False, True, False, False]


def test_thinking_commit_cancels_pending_answer_and_routes_new_turn(tmp_path):
    state = FakeState(tts_speed=8, thinker_delay_s=0.004, thinking_delay_s=0.65,
                      routing_replies=deque(["[think] Let me work through that."]),
                      decision_replies=deque(["[think] Let me consider the correction."]))

    async def scenario(b: Browser):
        b.autoplay = False
        await b.say(speech(0.96) + silence(0.64))
        async with asyncio.timeout(3):
            while b.end_ms < 400:
                await asyncio.sleep(0.01)
        await b.play(450)
        await b.say(speech(0.96) + silence(0.64))
        cut = await b.wait_for("barge_in", reply=1)
        assert cut["heard"] == "[neutral] Let me..."
        b.autoplay = True
        await b.wait_for("metrics", reply=2)
        assert not b.of("segment", reply=1, index=1)
        assert [e["text"] for e in b.of("segment", reply=2)] == [
            "Let me consider the correction.", "Here is the result of the reasoning.",
        ]
        assert not b.of("error")

    asyncio.run(call(scenario, tmp_path, state, live=True, two_pass=True))
    assert [r["enable_thinking"] for r in state.thinker_requests] == [False, True, False, True]
    assert state.thinking_cancelled == 1


def test_thinking_stream_failure_after_partial_answer_keeps_call_usable(tmp_path):
    state = FakeState(
        tts_speed=8, thinker_delay_s=0.002, thinking_delay_s=0,
        routing_replies=deque(["[think] Let me check."]),
        thinking_reply="[calm] The first part is clear.",
        thinking_stream_error="Fake reasoning stream disconnected",
    )

    async def scenario(b: Browser):
        await b.say(speech(0.96) + silence(0.64))
        metrics = await b.wait_for("metrics", reply=1)
        assert metrics["thinking_failed"]
        assert [e["text"] for e in b.of("segment", reply=1)] == [
            "Let me check.", "The first part is clear.", "I couldn't finish that answer.",
        ]
        await b.wait_for("transcript", reply=1,
                         text="Let me check. The first part is clear. I couldn't finish that answer.")
        assert not b.of("error")

    asyncio.run(call(scenario, tmp_path, state, live=True, two_pass=True))


def test_runtime_tool_registry_supports_multiple_tools_and_structured_arguments(tmp_path):
    used = []

    async def search(args):
        used.append(("web_search", args))
        source = {"title": "Release notes", "url": "https://example.com/release"}
        return {"results": [{**source, "snippet": "Released in May."}], "sources": [source]}

    async def convert(args):
        used.append(("convert_units", args))
        return {"value": 32}

    registry = ToolRegistry([
        Tool("web_search", "Find sources.", SEARCH_SCHEMA, search),
        Tool("convert_units", "Convert a numeric value.", {
            "type": "object", "properties": {"value": {"type": "number"}},
            "required": ["value"], "additionalProperties": False,
        }, convert),
    ])
    state = FakeState(tts_speed=8, thinker_delay_s=0.002, tool_call_xml=(
        "<tool_call>\n<function=convert_units>\n<parameter=value>10</parameter>\n</function>\n</tool_call>"
    ))

    async def scenario(b):
        await b.say(speech(0.96) + silence(0.64))
        metrics = await b.wait_for("metrics", reply=1)
        assert metrics["tool"] == "convert_units"
        assert [e["text"] for e in b.of("segment", reply=1)] == ["Let me check.", "I found the answer."]
        assert not b.of("error")
        state.tool_call_xml = (
            "<tool_call>\n<function=web_search>\n<parameter=query>Python releases</parameter>\n</function>\n</tool_call>"
        )
        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("metrics", reply=2, tool="web_search")
        assert b.of("sources", reply=2)[0]["items"] == [{"title": "Release notes", "url": "https://example.com/release"}]

    asyncio.run(call(scenario, tmp_path, state, live=True, tools_factory=lambda _: registry))
    assert used == [("convert_units", {"value": 10}), ("web_search", {"query": "Python releases"})]
    advertised = state.thinker_requests[0]["tools"]
    assert [t["function"]["name"] for t in advertised] == ["web_search", "convert_units"]
    assert state.thinker_requests[1]["messages"][-1] == {"role": "tool", "content": '{"value": 32}'}
    assert "tools" not in state.thinker_requests[1]


def test_thinking_can_select_a_tool_after_reasoning(tmp_path):
    executed = []

    async def lookup(args):
        executed.append(args)
        return {"snippet": "Found it."}

    registry = ToolRegistry([Tool("lookup", "Find requested information.", SEARCH_SCHEMA, lookup)])
    state = FakeState(tts_speed=8, thinker_delay_s=0.002, thinking_delay_s=0.03,
                      routing_replies=deque(["[think] Let me work through that."]), tool_after_thinking=True,
                      tool_call_xml="<tool_call><function=lookup><parameter=query>test</parameter></function></tool_call>")

    async def scenario(b):
        await b.say(speech(0.96) + silence(0.64))
        metrics = await b.wait_for("metrics", reply=1, tool="lookup")
        assert metrics["routed_to_think"]
        assert [e["text"] for e in b.of("segment", reply=1)] == [
            "Let me work through that.", "Let me check.", "I found the answer.",
        ]

    asyncio.run(call(scenario, tmp_path, state, live=True, two_pass=True, tools_factory=lambda _: registry))
    assert executed == [{"query": "test"}]
    assert [r["enable_thinking"] for r in state.thinker_requests] == [False, True, False]


def test_tool_registry_rejects_unregistered_and_invalid_calls(tmp_path):
    async def forbidden(_):
        raise AssertionError("An invalid model request reached the tool handler")

    registry = ToolRegistry([Tool("lookup", "Find requested information.", SEARCH_SCHEMA, forbidden)])
    state = FakeState(tts_speed=8, thinker_delay_s=0.002,
                      tool_call_xml="<tool_call><function=unknown></function></tool_call>")

    async def scenario(b):
        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("metrics", reply=1, tool_error="invalid_call")
        state.tool_call_xml = (
            "<tool_call><function=lookup><parameter=unexpected>test</parameter></function></tool_call>"
        )
        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("metrics", reply=2, tool_error="invalid_call")
        assert b.of("segment", reply=2)[-1]["text"] == "I couldn't run that tool."

    asyncio.run(call(scenario, tmp_path, state, live=True, tools_factory=lambda _: registry))
    assert len(state.thinker_requests) == 2


def test_running_tool_survives_commit_and_can_be_cancelled_by_the_caller(tmp_path):
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def lookup(_):
        started.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    tool = Tool("lookup", "Find requested information.", SEARCH_SCHEMA, lookup)
    state = FakeState(tts_speed=8, thinker_delay_s=0.002,
                      tool_call_xml="<tool_call><function=lookup><parameter=query>test</parameter></function></tool_call>",
                      decision_replies=deque(["[neutral] Let's talk about something else.", "[cancel_tool]"]))

    async def scenario(b):
        await b.say(speech(0.96) + silence(0.64))
        await asyncio.wait_for(started.wait(), 3)
        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("barge_in", reply=1)
        await b.wait_for("metrics", reply=2)
        assert not cancelled.is_set()
        await b.say(speech(0.96) + silence(0.64))
        await asyncio.wait_for(cancelled.wait(), 3)
        await b.wait_for("transcript", reply=3, text="I've stopped that.")

    asyncio.run(call(scenario, tmp_path, state, live=True, tools_factory=lambda _: ToolRegistry([tool])))


def test_search_results_stay_in_history_and_rules_reach_the_thinker(tmp_path):
    async def lookup(_args):
        source = {"title": "AI roundup", "url": "https://example.com/ai"}
        return {"today": "Thursday, December 17, 2026", "brief": "On December 16, 2026, Example Labs released X.",
                "sources": [source]}

    registry = ToolRegistry([Tool("web_search", "Search the web.", SEARCH_SCHEMA, lookup)])
    state = FakeState(tts_speed=8, thinker_delay_s=0.002, tool_call_xml=(
        "<tool_call>\n<function=web_search>\n<parameter=query>AI news this week</parameter>\n</function>\n</tool_call>"
    ))

    async def scenario(b):
        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("metrics", reply=1, tool="web_search")
        await b.play(60_000)
        state.tool_call_xml = None
        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("metrics", reply=2)

    asyncio.run(call(scenario, tmp_path, state, live=True, tools_factory=lambda _: registry))
    system = state.thinker_requests[0]["messages"][0]["content"]
    assert "web_search tool" in system and "Today is " in system
    follow_up = state.thinker_requests[-1]["messages"]
    roles = [m["role"] for m in follow_up]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert follow_up[2]["content"].endswith("</tool_call>")
    assert "December 16, 2026" in follow_up[3]["content"] and "example.com" not in follow_up[3]["content"]


def test_unkept_search_promise_is_not_spoken_and_the_search_runs(tmp_path):
    asked = []

    async def lookup(args):
        asked.append(args)
        return {"brief": "Nothing new was found.", "sources": []}

    registry = ToolRegistry([Tool("web_search", "Search the web.", SEARCH_SCHEMA, lookup)])
    state = FakeState(
        tts_speed=8, thinker_delay_s=0.002,
        replies=deque(["[neutral] Let me search for recent AI news. GPT-9 launched yesterday to everyone."]),
        tool_call_requires="did not call the tool",
        tool_call_xml="<tool_call><function=web_search><parameter=query>AI news</parameter></function></tool_call>",
    )

    async def scenario(b):
        await b.say(speech(0.96) + silence(0.64))
        metrics = await b.wait_for("metrics", reply=1, tool="web_search")
        assert metrics["search_promise_unkept"] and metrics["search_promise_recovered"]
        texts = [e["text"] for e in b.of("segment", reply=1)]
        assert texts[0] == "Let me search for recent AI news."
        assert not any("GPT-9" in t for t in texts)
        assert texts[-1] == "I found the answer."

    asyncio.run(call(scenario, tmp_path, state, live=True, tools_factory=lambda _: registry))
    assert asked == [{"query": "AI news"}]


def check_activities(events: list[dict]) -> dict[int, list[dict]]:
    """Every activity starts once, ends exactly once, and names an existing parent."""
    by_id: dict[int, list[dict]] = {}
    for e in events:
        if e.get("type") == "activity":
            by_id.setdefault(e["id"], []).append(e)
    for id, items in by_id.items():
        assert items[0]["phase"] == "start", items
        finals = [e for e in items if e["phase"] in ("end", "error", "cancel")]
        assert len(finals) == 1 and items[-1] is finals[0], items
        assert items[0]["parent"] is None or items[0]["parent"] in by_id
    return by_id


def test_activity_events_trace_reply_thinker_tool_and_tts(tmp_path):
    async def lookup(_args):
        await asyncio.sleep(0.05)
        return {"brief": "Two facts.", "sources": [{"title": "A", "url": "https://example.com/a"}]}

    registry = ToolRegistry([Tool("web_search", "Search the web.", SEARCH_SCHEMA, lookup)])
    state = FakeState(tts_speed=8, thinker_delay_s=0.002, tool_call_xml=(
        "<tool_call><function=web_search><parameter=query>AI news</parameter></function></tool_call>"
    ))

    async def scenario(b):
        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("metrics", reply=1, tool="web_search")
        await asyncio.sleep(0.05)
        by_id = check_activities(b.events)
        start = {id: items[0] for id, items in by_id.items()}
        reply = next(id for id, e in start.items() if e["kind"] == "reply")
        thinkers = {e["detail"]["purpose"]: id for id, e in start.items() if e["kind"] == "thinker"}
        assert set(thinkers) == {"reply", "tool_answer"}
        assert all(start[id]["parent"] == reply and start[id]["reply"] == 1 for id in thinkers.values())
        first = start[thinkers["reply"]]["detail"]
        assert first["audio_parts"] == 1 and first["tools"] == ["web_search"] and first["roles"] == "SU"
        phases = [e["phase"] for e in by_id[thinkers["reply"]]]
        assert phases == ["start", "headers", "first_chunk", "first", "tool_call", "end"]
        assert first["body_kb"] > 0 and first["audio_s"] > 0
        assert by_id[thinkers["reply"]][4]["detail"] == {"name": "web_search"}
        assert by_id[thinkers["reply"]][-1]["detail"]["tool_call"] is True
        tool = next(id for id, e in start.items() if e["kind"] == "tool")
        assert start[tool]["parent"] == reply and start[tool]["detail"]["args"] == {"query": "AI news"}
        assert by_id[tool][-1]["detail"] == {"sources": 1}
        assert by_id[tool][-1]["elapsed_ms"] >= 50
        tts = [id for id, e in start.items() if e["kind"] == "tts"]
        assert tts and all(start[id]["parent"] == reply for id in tts)
        assert [e["phase"] for e in by_id[tts[0]]] == ["start", "connected", "first_audio", "text_end", "end"]
        assert by_id[reply][-1]["phase"] == "end" and by_id[reply][-1]["detail"]["tool"] == "web_search"

    asyncio.run(call(scenario, tmp_path, state, live=True, tools_factory=lambda _: registry))


def test_tool_answer_is_spoken_by_the_tool_model_and_falls_back_to_the_thinker(tmp_path):
    answers = []

    async def lookup(_args):
        return {"today": "T", "question": "AI news", "results": [{"title": "A"}],
                "sources": [{"title": "A", "url": "https://example.com/a"}]}

    async def answer(result, context, parent):
        answers.append(context)
        if len(answers) == 2:
            raise RuntimeError("answer model unavailable")
        child = parent.child("answer")
        async with child.span():
            for part in ["[neutral] On December sixteenth, ", "Example Labs released X."]:
                yield part

    registry = ToolRegistry([Tool("web_search", "Search the web.", SEARCH_SCHEMA, lookup, answer=answer,
                                  history=lambda r: {"kept": r["question"]})])
    state = FakeState(tts_speed=8, thinker_delay_s=0.002, tool_call_xml=(
        "<tool_call><function=web_search><parameter=query>AI news</parameter></function></tool_call>"
    ))

    async def scenario(b):
        await b.say(speech(0.96) + silence(0.64))
        metrics = await b.wait_for("metrics", reply=1, tool="web_search")
        assert metrics["tool_answer_by"] == "tool"
        assert [e["text"] for e in b.of("segment", reply=1)] == [
            "Let me check.", "On December sixteenth, Example Labs released X."]
        answer_start = [e for e in b.of("activity", phase="start") if e["kind"] == "answer"][0]
        tool_start = [e for e in b.of("activity", phase="start") if e["kind"] == "tool"][0]
        assert answer_start["parent"] == tool_start["id"]
        await b.play(60_000)
        await b.say(speech(0.96) + silence(0.64))
        metrics = await b.wait_for("metrics", reply=2, tool="web_search")
        assert metrics["tool_answer_by"] == "thinker" and "unavailable" in metrics["tool_answer_error"]
        assert b.of("segment", reply=2)[-1]["text"] == "I found the answer."

    asyncio.run(call(scenario, tmp_path, state, live=True, tools_factory=lambda _: registry))
    assert answers[0]["said"] == "Let me check." and "Output format" in answers[0]["system"]
    assert answers[1]["earlier"] and "Example Labs" in answers[1]["earlier"][-1]
    purposes = [r["messages"][-1]["role"] for r in state.thinker_requests]
    assert purposes.count("tool") == 1  # only the fallback asked the Thinker to answer from the result
    second_reply = state.thinker_requests[1]["messages"]
    assert [m["role"] for m in second_reply] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert second_reply[3]["content"] == '{"kept": "AI news"}'


def test_greet_on_start_and_emotions_disabled_by_default(tmp_path):
    from backend.prompts import GREETINGS

    async def scenario(b: Browser) -> None:
        await b.wait_for("metrics", reply=1)
        segments = b.of("segment", reply=1)
        assert len(segments) >= 1
        assert " ".join(s["text"] for s in segments) in GREETINGS
        assert len(b.audio) > 0
        await b.play(60_000)
        await b.say(silence(0.64) + speech(1.0) + silence(1.0))
        await b.wait_for("metrics", reply=2)

    state = asyncio.run(call(scenario, tmp_path, live=False, greet=True))
    assert state.tts_requests[0]["instructions"] == PACE
    assert state.tts_requests[1]["instructions"] == PACE
    messages = state.thinker_requests[0]["messages"]
    assert [m["role"] for m in messages] == ["system", "assistant", "user"]
    assert messages[1]["content"].removeprefix("[neutral] ") in GREETINGS


def test_greeting_and_replies_use_tts_connections_opened_ahead(tmp_path):
    async def scenario(b):
        greeting = await b.wait_for("metrics", reply=1)
        assert greeting["first_audio_ms"] > 0
        await b.play(60_000)
        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("metrics", reply=2)
        connected = [e for e in b.events if e.get("type") == "activity" and e["phase"] == "connected"]
        assert [e["reply"] for e in connected] == [1, 2]
        assert all(e["detail"] == {"early": True} for e in connected)
        check_activities(b.events)

    asyncio.run(call(scenario, tmp_path, FakeState(tts_speed=8, thinker_delay_s=0.002), live=True, greet=True))


def test_tts_instructions_join_emotion_and_pace():
    from backend.session import Session
    for emotions, pace, emotion, want in [
        (False, "Speak briskly", "Sound happy.", "Speak briskly."),
        (True, "Speak briskly", "Sound happy.", "Sound happy. Speak briskly."),
        (True, "", "Sound happy.", "Sound happy."),
        (False, "", "Sound happy.", None),
        (True, "Speak briskly", None, "Speak briskly."),
    ]:
        fake = type("S", (), {"settings": Settings(tts_emotions=emotions, tts_pace=pace)})()
        assert Session._tts_instructions(fake, emotion) == want


def test_thinker_warm_up_sends_one_tiny_request_at_call_start(tmp_path):
    async def scenario(b: Browser) -> None:
        await b.say(silence(0.64) + speech(1.28) + silence(1.0))
        await b.wait_for("metrics", reply=1)
        (start,) = [e for e in b.of("activity") if e["phase"] == "start" and e["detail"].get("purpose") == "warmup"]
        assert start["kind"] == "thinker" and start["detail"]["audio_parts"] == 1
        assert not b.of("error")

    state = asyncio.run(call(scenario, tmp_path, warmup=True))
    warm, reply = state.thinker_requests
    assert warm["max_tokens"] == 1 and [m["role"] for m in warm["messages"]] == ["system", "user"]
    assert reply["max_tokens"] > 1


def test_older_caller_turns_go_to_the_thinker_as_their_transcript(tmp_path):
    async def scenario(b: Browser) -> None:
        await b.say(silence(0.64) + speech(1.28) + silence(1.0))
        await b.wait_for("metrics", reply=1)
        caller = await b.wait_for("caller_text", reply=1)
        assert caller["text"].startswith("I spoke for ")
        await b.play(60_000)
        await b.say(silence(0.64) + speech(1.0) + silence(1.0))
        await b.wait_for("metrics", reply=2)
        stt = [e for e in b.of("activity") if e["kind"] == "stt" and e["phase"] == "end"]
        assert stt and stt[0]["detail"]["chars"] == len(caller["text"])

    state = asyncio.run(call(scenario, tmp_path, history_audio_turns=0))
    assert state.stt_requests[0]["sample_rate"] == 16000 and state.stt_requests[0]["language"] == "en"
    messages = state.thinker_requests[1]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1]["content"].startswith("I spoke for ")
    assert isinstance(messages[3]["content"], list)  # the new turn is still audio


def _thinker_phases(b: Browser) -> dict[str, list[str]]:
    starts = {e["id"]: e["detail"]["purpose"] for e in b.of("activity") if e["kind"] == "thinker" and e["phase"] == "start"}
    phases: dict[str, list[str]] = {}
    for e in b.of("activity"):
        if e["id"] in starts:
            phases.setdefault(f'{starts[e["id"]]}#{e["id"]}', []).append(e["phase"])
    return phases


def test_early_start_at_eager_becomes_the_reply(tmp_path):
    async def scenario(b: Browser) -> None:
        await b.say(silence(0.64) + speech(1.28) + silence(1.0))
        metrics = await b.wait_for("metrics", reply=1)
        assert metrics["early_start_ms"] >= 0 and metrics["first_audio_ms"] >= metrics["first_text_ms"] >= 0
        (phases,) = _thinker_phases(b).values()
        assert "became_reply" in phases and phases[-1] == "end"
        assert len(b.audio) > 0 and not b.of("error")
        (tts,) = [e for e in b.of("activity") if e["kind"] == "tts" and e["phase"] == "connected"]
        assert tts["detail"]["early"] is True  # the connection opened at "eager" was handed over

    state = asyncio.run(call(scenario, tmp_path, live=True, thinker_early_start=True))
    assert len(state.thinker_requests) == 1


def test_early_start_is_cancelled_when_the_caller_keeps_talking(tmp_path):
    async def scenario(b: Browser) -> None:
        # One quiet chunk (eager), then speech again (resumed), then a real end.
        await b.say(silence(0.64) + speech(1.28) + silence(0.32) + speech(0.96) + silence(1.0))
        await b.wait_for("metrics", reply=1)
        assert [e["event"] for e in b.of("turn")][:4] == ["turn_start", "eager", "resumed", "eager"]
        phases = list(_thinker_phases(b).values())
        # The first early request may be cancelled before it is even sent (ticks arrive in a burst here).
        assert [("became_reply" in p) for p in phases][-1] and sum("became_reply" in p for p in phases) == 1
        assert len(b.of("reply_start")) == 1 and not b.of("error")

    state = asyncio.run(call(scenario, tmp_path, thinker_early_start=True))
    last = state.thinker_requests[-1]["messages"][-1]["content"][0]["input_audio"]["data"]
    assert len(base64.b64decode(last)) > 2 * 16000 * 2.2  # the whole turn, both stretches of speech


def test_uncertain_opening_recovers_public_search_in_both_passes(tmp_path):
    async def lookup(args):
        return {"brief": "Found the documentation."}

    registry = ToolRegistry([Tool("web_search", "Search", SEARCH_SCHEMA, lookup)])
    for two_pass in (False, True):
        uncertain = "[neutral] Unfortunately, I'm not sure about that."
        state = FakeState(
            tts_speed=8, thinker_delay_s=0.002, replies=deque([uncertain]),
            routing_replies=deque(["[think] Let me think."]), thinking_reply=uncertain,
            tool_call_requires="your draft expressed uncertainty",
            tool_call_xml="<tool_call><function=web_search><parameter=query>API docs</parameter></function></tool_call>",
        )

        async def scenario(b):
            await b.say(speech(0.96) + silence(0.64))
            metrics = await b.wait_for("metrics", reply=1, tool="web_search")
            assert metrics["uncertain_response_held"] and metrics["tool_answer_first_audio_ms"] > 0
            texts = [e["text"] for e in b.of("segment", reply=1)]
            assert not any("not sure" in t for t in texts)
            assert texts[-1] == "I found the answer."

        asyncio.run(call(scenario, tmp_path, state, live=True, two_pass=two_pass, tools_factory=lambda _: registry))


def test_early_decision_becomes_the_barge_in_reply_after_turn_end(tmp_path):
    async def scenario(b: Browser) -> None:
        b.autoplay = False  # the agent stays audible, so the caller's turn is an interruption
        await b.say(silence(0.64) + speech(1.0) + silence(1.0))
        await b.wait_for("segment", reply=1, index=1)
        await b.play(1200)
        await b.say(speech(1.0) + silence(1.0))
        barge = await b.wait_for("barge_in")
        assert barge["reason"] == "new_turn"
        b.autoplay = True
        metrics = await b.wait_for("metrics", reply=2)
        assert metrics["early_start_ms"] >= 0
        decisions = [p for name, p in _thinker_phases(b).items() if name.startswith("decision")]
        assert len(decisions) == 1 and "became_reply" in decisions[0]
        tts = [e for e in b.of("activity") if e["kind"] == "tts" and e["phase"] == "connected" and e["reply"] == 2]
        assert tts and tts[0]["detail"]["early"] is True  # opened when the decision started
        assert not b.of("error")

    asyncio.run(call(scenario, tmp_path, live=True, thinker_early_start=True))


def test_early_decision_resumes_only_after_turn_end(tmp_path):
    async def scenario(b: Browser):
        await b.say(speech(0.96) + silence(0.64))
        await b.wait_for("reply_start", reply=1)
        await b.say(speech(0.32) + silence(0.64))
        await b.wait_for("resume", id=1)
        events = [(e["type"], e.get("event")) for e in b.events if e["type"] in ("turn", "resume")]
        assert events.index(("resume", None)) > max(i for i, e in enumerate(events) if e == ("turn", "turn_end"))
        await b.wait_for("metrics", reply=1)
        assert len(b.of("reply_start")) == 1 and not b.of("error")

    asyncio.run(call(scenario, tmp_path, FakeState(thinker_delay_s=0.035, tts_speed=8), live=True,
                     thinker_early_start=True))
