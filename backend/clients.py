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
