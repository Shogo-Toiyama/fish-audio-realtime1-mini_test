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
from aiohttp import web

from backend.clients import stop_modal_containers
from backend.config import Settings
from backend.fakes import FakeState, start_fakes
from backend.server import make_app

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


async def call(scenario, tmp_path, state: FakeState | None = None, *, live: bool = False) -> FakeState:
    state = state or FakeState()
    runners, urls = await start_fakes(state, ports=(0, 0, 0))
    settings = Settings(tts_live=live)
    settings.atd_url, settings.thinker_url, settings.tts_url = urls["atd"], urls["thinker"], urls["tts"]
    runner = web.AppRunner(make_app(settings, fake=True, runs=tmp_path))
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        async with aiohttp.ClientSession() as http:
            async with http.ws_connect(f"http://127.0.0.1:{port}/ws") as ws:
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

    state = asyncio.run(call(scenario, tmp_path))
    (request,) = state.thinker_requests
    assert set(request) == {"model", "messages", "stream", "max_tokens", "temperature"}
    roles = [m["role"] for m in request["messages"]]
    assert roles == ["system", "user"]
    seconds = wav_seconds(request["messages"][1]["content"][0]["input_audio"]["data"])
    assert 1.2 <= seconds <= 2.4  # the turn plus its lead, not the silence before it
    first, second = state.tts_requests
    assert first["instructions"] and first["instructions"] == second["instructions"]
    assert all(r["voice"] == "Ryan" and r["max_new_tokens"] > 0 for r in state.tts_requests)
    assert True in state.playing_messages and state.playing_messages[-1] is False


def test_history_goes_to_the_next_turn(tmp_path):
    async def scenario(b: Browser) -> None:
        await b.say(silence(0.64) + speech(1.0) + silence(1.0))
        await b.wait_for("metrics", reply=1)
        await b.say(speech(1.0) + silence(1.0))
        await b.wait_for("metrics", reply=2)
        assert [s["emotion"] for s in b.of("segment", reply=2)] == ["empathetic", "empathetic"]

    state = asyncio.run(call(scenario, tmp_path))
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
                {"app_id": "ap-target", "description": "fish-realtime1-mini-test"},
                {"app_id": "ap-other", "description": "other-app"},
            ]), ""
        if cmd[1:3] == ["container", "list"]:
            return 0, warning + json.dumps([
                {"Container ID": "ta-1", "App ID": "ap-target"},
                {"container_id": "ta-2", "app_id": "ap-target"},
                {"container_id": "ta-other", "app_id": "ap-other"},
            ]), ""
        if cmd[1:3] == ["container", "stop"]:
            if cmd[-1] == "ta-2":
                return 1, "", "Container 'ta-2' is already stopped."
            return 0, "", ""
        raise AssertionError(f"unexpected command: {cmd}")

    stopped = asyncio.run(stop_modal_containers(Settings(), run_cmd=fake_run))
    assert stopped == ["ta-1", "ta-2"]
    assert any(cmd == ["/usr/local/bin/modal", "container", "stop", "-y", "ta-1"] for cmd in commands)
    assert any(cmd == ["/usr/local/bin/modal", "container", "stop", "-y", "ta-2"] for cmd in commands)
    assert not any("ta-other" in cmd for cmd in commands)


def test_api_hangup_closes_session_before_stopping_containers(tmp_path):
    async def scenario() -> None:
        runners, urls = await start_fakes(FakeState(), ports=(0, 0, 0))
        settings = Settings()
        settings.atd_url, settings.thinker_url, settings.tts_url = urls["atd"], urls["thinker"], urls["tts"]
        calls: list[dict] = []

        async def fake_stop(s: Settings) -> list[str]:
            calls.append({"active": len(app["active_sessions"]), "app_name": s.modal_app_name})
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
                    async with http.post(f"http://127.0.0.1:{port}/api/hangup") as resp:
                        data = await resp.json()
                    assert resp.status == 200
                    assert data == {"ok": True, "stopped": ["ta-a", "ta-b"]}
                    assert calls == [{"active": 0, "app_name": "fish-realtime1-mini-test"}]
                    browser.reader.cancel()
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
    assert config["voice"] == "Ryan" and config["instructions"]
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
    assert first.startswith(DEFAULT_PERSONA) and first.endswith(OUTPUT_RULES)
    assert second == "You are a pirate tutor.\n\n" + OUTPUT_RULES  # the too-long prompt was refused
    assert PRESETS[0]["id"] == "expert" and PRESETS[0]["persona"] == DEFAULT_PERSONA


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
    assert "[neutral]" in data["output_rules"] and data["max_chars"] == 8000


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
