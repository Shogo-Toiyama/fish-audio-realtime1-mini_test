"""Local web server: serves the frontend and runs one voice-agent Session per browser WebSocket.

    python -m backend.server            # real services on Modal (billed while they run)
    python -m backend.server --fake     # local fakes of ATD / Thinker / TTS, no Modal at all

WebSocket ``/ws`` protocol
  browser -> server  binary: caller audio, 16 kHz mono PCM16 (any frame size, in order)
                     text:   {"type": "played", "samples": <playback cursor>}
                             {"type": "paused", "id": <pause id>, "samples": <stop cursor>}
                             {"type": "prompt", "persona": <system prompt persona>} (applies from the next reply)
                             {"type": "voice", "voice": <speaker name>} (applies from the next reply)
  server -> browser  binary: agent audio, 24 kHz mono PCM16, to be queued for playback
                     text:   pause, resume and flush playback commands and events: tick, turn, reply_start,
                             segment, transcript, barge_in, metrics, thinking_playback, prompt, error, ready
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import json
import logging
import time
from pathlib import Path

import aiohttp
from aiohttp import WSMsgType, web

from .audio import AGENT_RATE
from .clients import SERVICE_HEALTH, stop_modal_containers, wake_one, wake_up
from .config import Settings, TTS_VOICES
from .prompts import MAX_PERSONA_CHARS, OUTPUT_RULES, PRESETS
from .session import Session
from .tools import ToolRegistry

log = logging.getLogger("backend.server")
FRONTEND = Path(__file__).resolve().parent.parent / "frontend"


class WebSocketOutput:
    """Session output over the browser WebSocket; also writes every event to a JSONL log."""

    def __init__(self, ws: web.WebSocketResponse, log_path: Path | None) -> None:
        self.ws = ws
        self.started = time.monotonic()
        self.log_file = log_path.open("a") if log_path else None

    async def audio(self, pcm: bytes) -> None:
        if not self.ws.closed:
            await self.ws.send_bytes(pcm)

    async def event(self, event: dict) -> None:
        event = {"t": round(time.monotonic() - self.started, 3), **event}
        if self.log_file and event.get("type") not in ("tick", "transcript"):
            self.log_file.write(json.dumps(event) + "\n")
            self.log_file.flush()
        if not self.ws.closed:
            await self.ws.send_str(json.dumps(event))

    def close(self) -> None:
        if self.log_file:
            self.log_file.close()


COOKIE = "fish_session"
COOKIE_MAX_AGE = 7 * 24 * 3600


def _session_token(password: str) -> str:
    """The cookie value: derived from the password, so changing the password signs everyone out."""
    return hmac.new(password.encode(), b"fish-voice-session-v1", hashlib.sha256).hexdigest()


def _authorized(request: web.Request, password: str) -> bool:
    return hmac.compare_digest(request.cookies.get(COOKIE, ""), _session_token(password))


@web.middleware
async def require_password(request: web.Request, handler):
    """Everything but the page itself needs the session cookie; with no APP_PASSWORD set the app is open (local use).

    The page and /static/ stay public so the orb shows behind the password prompt; they hold no secrets."""
    password = request.app["settings"].app_password
    public = (request.method == "GET" and request.path == "/") or request.path.startswith("/static/") \
        or request.path in ("/login", "/api/auth")
    if not password or public or _authorized(request, password):
        return await handler(request)
    raise web.HTTPUnauthorized(text="login required")


async def auth_status(request: web.Request) -> web.Response:
    password = request.app["settings"].app_password
    return web.json_response({"required": bool(password), "authenticated": not password or _authorized(request, password)})


async def login(request: web.Request) -> web.Response:
    password = request.app["settings"].app_password
    if not password:
        return web.json_response({"ok": True})
    failures: list[float] = request.app["login_failures"]
    now = time.monotonic()
    failures[:] = [t for t in failures if now - t < 60]
    if len(failures) >= 10:  # all clients together: a guessing run is slowed to ten tries a minute
        return web.json_response({"ok": False, "error": "Too many attempts. Wait a minute."}, status=429)
    try:
        given = str((await request.json()).get("password", ""))
    except (ValueError, AttributeError):
        given = ""
    if not hmac.compare_digest(hashlib.sha256(given.encode()).digest(), hashlib.sha256(password.encode()).digest()):
        failures.append(now)
        await asyncio.sleep(1)
        return web.json_response({"ok": False, "error": "Wrong password."}, status=401)
    response = web.json_response({"ok": True})
    response.set_cookie(COOKIE, _session_token(password), max_age=COOKIE_MAX_AGE, httponly=True, samesite="Lax",
                        secure=request.secure or request.headers.get("X-Forwarded-Proto") == "https")
    return response


@web.middleware
async def revalidate_frontend(request: web.Request, handler):
    """Make the browser check the page and scripts on every load, so an edited app.js is never served stale."""
    response = await handler(request)
    if request.path == "/" or request.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


async def index(_request: web.Request) -> web.FileResponse:
    return web.FileResponse(FRONTEND / "index.html")


async def config(request: web.Request) -> web.Response:
    settings: Settings = request.app["settings"]
    planner = settings.research_planner
    if planner == "auto":
        planner = "gemini" if settings.gemini_api_key else "anthropic" if settings.anthropic_api_key else "none"
    if (planner == "gemini" and not settings.gemini_api_key) or (planner == "anthropic" and not settings.anthropic_api_key):
        planner = "none"
    plan_model = settings.research_plan_model if planner == "gemini" else settings.research_model if planner == "anthropic" else "No model"
    research_model = settings.research_model if settings.anthropic_api_key else "No model configured"
    return web.json_response({"fake": request.app["fake"], "voice": settings.tts_voice,
                              "voices": [{"name": name, "language": language} for name, language in TTS_VOICES.items()],
                              "language": settings.tts_language, "scene_models": {
                                  "atd": "Realtime1-Mini ATD", "thinker": settings.thinker_model.rsplit("/", 1)[-1],
                                  "tts": "Qwen3-TTS 1.7B", "stt": "Whisper large-v3-turbo",
                                  "plan": plan_model, "search": "Brave Search", "select_articles": research_model + " · optional",
                                  "fetch_article": "Article extractor", "assess_evidence": research_model,
                                  "answer": research_model, "tool": "Session orchestrator", "playback": "Browser audio",
                              }})


async def prompts(_request: web.Request) -> web.Response:
    """Persona presets for the frontend, and the output rules the backend always appends."""
    return web.json_response({"presets": PRESETS, "output_rules": OUTPUT_RULES, "max_chars": MAX_PERSONA_CHARS})


async def wake(request: web.Request) -> web.Response:
    """Ping one service (/api/wake/{name}) or all of them (/api/wake) so cold containers start now.

    On Modal this starts billing."""
    name = request.match_info.get("name")
    if name and name not in SERVICE_HEALTH:
        return web.json_response({"ok": False, "error": f"unknown service {name}"}, status=404)
    names = [name] if name else list(SERVICE_HEALTH)
    ready: set[str] = request.app["ready_services"]
    ready.difference_update(names)  # (re)starting: not confirmed until this check answers
    try:
        if name:
            seconds = {name: await wake_one(request.app["http"], request.app["settings"], name)}
        else:
            seconds = await wake_up(request.app["http"], request.app["settings"])
        ready.update(seconds)
        return web.json_response({"ok": True, "seconds": {k: round(v, 1) for k, v in seconds.items()}})
    except Exception as exc:  # noqa: BLE001
        return web.json_response({"ok": False, "error": str(exc) or type(exc).__name__}, status=502)


async def hangup(request: web.Request) -> web.Response:
    """Ensure active sessions are closed, then stop running Modal containers so billing ends at once."""
    for ws, session in list(request.app["active_sessions"]):
        if not ws.closed:
            await ws.close()
        await session.close()
    if request.app["fake"]:
        return web.json_response({"ok": True, "fake": True, "stopped": []})
    # A container that has not answered its start-up check may still be creating its memory snapshot;
    # stopping it then throws the snapshot away. The Modal CLI cannot tell which service a container
    # belongs to, so stop nothing unless every service has answered; Modal stops the rest after
    # scaledown_window (5 min).
    waiting = sorted(set(SERVICE_HEALTH) - request.app["ready_services"])
    if waiting:
        return web.json_response({"ok": True, "stopped": [], "skipped": True, "not_ready": waiting})
    # Give Modal a brief moment to register closed connections before stopping containers so it does not respawn them.
    await asyncio.sleep(0.3)
    try:
        stopped = await request.app["stop_containers"](request.app["settings"])
        return web.json_response({"ok": True, "stopped": stopped})
    except Exception as exc:  # noqa: BLE001
        return web.json_response({"ok": False, "error": str(exc) or type(exc).__name__}, status=502)


async def websocket(request: web.Request) -> web.WebSocketResponse:
    voice = request.query.get("voice")
    if voice is not None and voice not in TTS_VOICES:
        raise web.HTTPBadRequest(text="Unsupported voice")
    ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 22)
    await ws.prepare(request)
    runs: Path = request.app["runs"]
    runs.mkdir(parents=True, exist_ok=True)
    output = WebSocketOutput(ws, runs / f"session-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    tools_factory = request.app["tools_factory"]
    tools = tools_factory(request.app["http"]) if tools_factory else (ToolRegistry([]) if request.app["fake"] else None)
    session = Session(request.app["settings"], request.app["http"], output, tools=tools, voice=voice)
    entry = (ws, session)
    request.app["active_sessions"].add(entry)
    try:
        await session.start()
    except Exception as exc:  # noqa: BLE001
        request.app["active_sessions"].discard(entry)
        await output.event({"type": "error", "where": "atd", "message": f"cannot open turn detection: {exc}"})
        await ws.close()
        output.close()
        return ws
    request.app["ready_services"].add("atd")  # the turn-detection WebSocket opened, so the ATD is up
    await output.event({"type": "ready", "voice": session.voice})
    if request.app["settings"].greet_on_start:
        session.greet()
    try:
        async for message in ws:
            if message.type == WSMsgType.BINARY:
                await session.push_audio(message.data)
            elif message.type == WSMsgType.TEXT:
                data = json.loads(message.data)
                if data.get("type") == "played":
                    samples = data.get("samples")
                    await session.played(samples * 1000 / AGENT_RATE if type(samples) is int
                                         else float(data.get("ms", 0)))
                elif data.get("type") == "paused":
                    if type(data.get("id")) is int and type(data.get("samples")) is int:
                        await session.paused(data["id"], data["samples"])
                elif data.get("type") == "prompt":
                    await session.set_persona(data.get("persona", ""))
                elif data.get("type") == "voice":
                    await session.set_voice(data.get("voice"))
            elif message.type == WSMsgType.ERROR:
                break
    finally:
        request.app["active_sessions"].discard(entry)
        await session.close()
        output.close()
    return ws


def make_app(
    settings: Settings,
    fake: bool = False,
    runs: Path | None = None,
    stop_containers=None,
    tools_factory=None,
) -> web.Application:
    app = web.Application(middlewares=[require_password, revalidate_frontend])
    app["settings"], app["fake"] = settings, fake
    app["runs"] = runs or Path(__file__).resolve().parent / "runs"
    app["active_sessions"] = set()
    app["login_failures"] = []
    app["ready_services"] = set()  # services whose start-up check answered (see hangup)
    app["stop_containers"] = stop_containers or stop_modal_containers
    app["tools_factory"] = tools_factory

    async def http_session(app: web.Application):
        app["http"] = aiohttp.ClientSession()
        yield
        await app["http"].close()

    app.cleanup_ctx.append(http_session)
    app.add_routes([
        web.get("/api/auth", auth_status),
        web.post("/login", login),
        web.get("/", index),
        web.get("/api/config", config),
        web.get("/api/prompts", prompts),
        web.post("/api/wake", wake),
        web.post("/api/wake/{name}", wake),
        web.post("/api/hangup", hangup),
        web.get("/ws", websocket),
        web.static("/static", FRONTEND),
    ])
    return app


async def _main(host: str, port: int, fake: bool) -> None:
    settings = Settings()
    runners = []
    if fake:
        from .fakes import FakeState, start_fakes

        runners, urls = await start_fakes(FakeState(speech_threshold=0.03), ports=(0, 0, 0))
        settings.atd_url, settings.thinker_url, settings.tts_url = urls["atd"], urls["thinker"], urls["tts"]
        print("using local fakes:", urls)
    else:
        print("using Modal services:", settings.thinker_url, settings.tts_url, settings.atd_url)
    runner = web.AppRunner(make_app(settings, fake))
    await runner.setup()
    await web.TCPSite(runner, host, port).start()
    print(f"open http://{host}:{port}/")
    try:
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()
        for r in runners:
            await r.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="Local voice-agent backend")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--fake", action="store_true", help="use local fakes instead of the Modal services")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        asyncio.run(_main(args.host, args.port, args.fake))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
