"""Clients for the three Modal services: ATD (WebSocket), Thinker (streamed chat) and TTS (streamed PCM)."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

import aiohttp

from .config import Settings

log = logging.getLogger("backend.clients")


class ServiceError(RuntimeError):
    pass


class TurnDetector:
    """One ATD session: send 16 kHz PCM16 and the agent's playing state, read one tick per 320 ms of audio."""

    def __init__(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        self.ws = ws
        self.playing = False

    @classmethod
    async def open(cls, http: aiohttp.ClientSession, settings: Settings) -> "TurnDetector":
        ws = await http.ws_connect(settings.atd_ws_url, heartbeat=20, max_msg_size=1 << 24)
        return cls(ws)

    async def send_audio(self, pcm: bytes) -> None:
        if not self.ws.closed:
            await self.ws.send_bytes(pcm)

    async def set_playing(self, value: bool) -> None:
        if value != self.playing and not self.ws.closed:
            self.playing = value
            await self.ws.send_str(json.dumps({"type": "playing", "value": value}))

    async def ticks(self) -> AsyncIterator[dict]:
        async for message in self.ws:
            if message.type == aiohttp.WSMsgType.TEXT:
                tick = json.loads(message.data)
                if tick.get("type") == "error":
                    raise ServiceError(f"ATD: {tick.get('code')}: {tick.get('message')}")
                yield tick
            elif message.type in (aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSED):
                break

    async def close(self) -> None:
        await self.ws.close()


class Thinker:
    """Streamed /v1/chat/completions of the Fish Thinker (sglang-omni with the streaming patch)."""

    def __init__(self, http: aiohttp.ClientSession, settings: Settings) -> None:
        self.http, self.settings = http, settings
        self.url = settings.thinker_url.rstrip("/") + "/v1/chat/completions"
        self.usage: dict | None = None
        self.finish_reason: str | None = None

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        """Yield text deltas. Closing the generator closes the request, which aborts the generation."""
        body = {
            "model": self.settings.thinker_model,
            "messages": messages,
            "stream": True,
            "max_tokens": self.settings.thinker_max_tokens,
            "temperature": self.settings.thinker_temperature,
        }
        self.usage = self.finish_reason = None
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=120)
        async with self.http.post(self.url, json=body, timeout=timeout) as reply:
            if reply.status != 200:
                raise ServiceError(f"Thinker HTTP {reply.status}: {(await reply.text())[:300]}")
            async for raw in reply.content:
                line = raw.strip()
                if not line.startswith(b"data:") or line == b"data: [DONE]":
                    continue
                data = json.loads(line[5:])
                if data.get("error"):
                    raise ServiceError(f"Thinker: {str(data['error'])[:300]}")
                if data.get("usage"):
                    self.usage = data["usage"]
                for choice in data.get("choices") or []:
                    if choice.get("finish_reason"):
                        self.finish_reason = choice["finish_reason"]
                    text = (choice.get("delta") or {}).get("content")
                    if text:
                        yield text


class Speech:
    """Streamed /v1/audio/speech of the Qwen3-TTS server: 24 kHz mono PCM16."""

    def __init__(self, http: aiohttp.ClientSession, settings: Settings) -> None:
        self.http, self.settings = http, settings
        self.url = settings.tts_url.rstrip("/") + "/v1/audio/speech"

    async def connect_live(self):
        return await self.http.ws_connect(self.url + "/stream", heartbeat=20)

    @staticmethod
    def frame_budget(text: str) -> int:
        """Codec frames (12/s) allowed for ``text``: about twice a slow reading, so a runaway stops early."""
        return int(12 * (2.0 + len(text) / 6.0))

    async def stream(self, text: str, instructions: str | None) -> AsyncIterator[bytes]:
        body = {
            "input": text,
            "voice": self.settings.tts_voice,
            "language": self.settings.tts_language,
            "instructions": instructions,
            "response_format": "pcm",
            "stream": True,
            "chunk_size": self.settings.tts_chunk_size,
            "max_new_tokens": self.frame_budget(text),
        }
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=60)
        carry = b""
        async with self.http.post(self.url, json=body, timeout=timeout) as reply:
            if reply.status != 200:
                raise ServiceError(f"TTS HTTP {reply.status}: {(await reply.text())[:300]}")
            async for chunk in reply.content.iter_any():
                data = carry + chunk
                cut = len(data) - len(data) % 2  # keep whole samples
                carry = data[cut:]
                if cut:
                    yield data[:cut]


SERVICE_HEALTH = {"thinker": "/v1/models", "tts": "/health", "atd": "/health"}


async def wake_one(http: aiohttp.ClientSession, settings: Settings, name: str) -> float:
    """Touch one service so a cold container starts restoring now; return seconds until it answered."""
    import time

    base = {"thinker": settings.thinker_url, "tts": settings.tts_url, "atd": settings.atd_url}[name]
    t0 = time.monotonic()
    async with http.get(base.rstrip("/") + SERVICE_HEALTH[name], timeout=aiohttp.ClientTimeout(total=900)) as reply:
        await reply.read()
        if reply.status != 200:
            raise ServiceError(f"{name} health HTTP {reply.status}")
    return time.monotonic() - t0


async def wake_up(http: aiohttp.ClientSession, settings: Settings) -> dict[str, float]:
    """Touch every service; return seconds until each answered."""
    import asyncio

    names = list(SERVICE_HEALTH)
    seconds = await asyncio.gather(*(wake_one(http, settings, n) for n in names))
    return dict(zip(names, seconds))


def _row_field(row: dict, *keys: str) -> str:
    norm = {str(k).lower().replace(" ", "_"): v for k, v in row.items()}
    for key in keys:
        val = norm.get(key)
        if val:
            return str(val)
    return ""


async def _run_cli(cmd: list[str], timeout: float = 30.0) -> tuple[int, str, str]:
    import asyncio

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise ServiceError(f"command timed out: {' '.join(cmd)}")
    return proc.returncode or 0, stdout.decode(errors="replace"), stderr.decode(errors="replace")


def _parse_json_array(text: str) -> list:
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "[":
            continue
        try:
            data, _ = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(data, list):
            return data
    raise ServiceError(f"unexpected output from modal CLI: {text.strip()[:300]}")


async def stop_modal_containers(
    settings: Settings,
    run_cmd=_run_cli,
) -> list[str]:
    """Stop every running Modal container belonging to ``settings.modal_app_name``."""
    import asyncio
    import shutil
    import sys
    from pathlib import Path

    sibling = Path(sys.executable).resolve().parent / settings.modal_cli
    modal_bin = (
        shutil.which(settings.modal_cli)
        or (str(sibling) if sibling.is_file() else None)
        or (settings.modal_cli if "/" in settings.modal_cli else None)
    )
    if not modal_bin:
        raise ServiceError(f"Modal CLI '{settings.modal_cli}' not found in PATH")

    app_ids: set[str] = set()
    rc, out, _ = await run_cmd([modal_bin, "app", "list", "--json"])
    if rc == 0 and "[" in out:
        try:
            for app in _parse_json_array(out):
                if isinstance(app, dict) and _row_field(app, "name", "app_name", "description") == settings.modal_app_name:
                    app_id = _row_field(app, "app_id", "id")
                    if app_id:
                        app_ids.add(app_id)
        except (ServiceError, json.JSONDecodeError):
            pass

    list_cmd = [modal_bin, "container", "list", "--json"]
    if len(app_ids) == 1:
        list_cmd.extend(["--app-id", next(iter(app_ids))])
    rc, out, err = await run_cmd(list_cmd)
    if rc != 0:
        raise ServiceError(f"modal container list failed: {(err or out).strip()[:300]}")

    containers = _parse_json_array(out) if out.strip() else []

    container_ids: list[str] = []
    seen: set[str] = set()
    for row in containers:
        if not isinstance(row, dict):
            continue
        cid = _row_field(row, "container_id", "id")
        if not cid or cid in seen:
            continue
        row_app_id = _row_field(row, "app_id")
        row_app_name = _row_field(row, "app_name", "name")
        if app_ids:
            if row_app_id and row_app_id not in app_ids:
                continue
        elif row_app_name != settings.modal_app_name:
            continue
        seen.add(cid)
        container_ids.append(cid)

    if not container_ids:
        return []

    async def _stop_one(cid: str) -> None:
        stop_rc, stop_out, stop_err = await run_cmd([modal_bin, "container", "stop", "-y", cid])
        if stop_rc != 0:
            msg = (stop_err or stop_out).strip()
            if "already stopped" in msg.lower():
                return
            raise ServiceError(f"modal container stop {cid} failed: {msg[:300]}")

    await asyncio.gather(*(_stop_one(cid) for cid in container_ids))
    return container_ids
