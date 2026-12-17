"""Lightweight HTTP/SSE and WebSocket reverse proxy for the 3 co-located models.

Routes requests by path prefix to independent local model servers:
  /thinker/* -> http://127.0.0.1:8003/*  (Fish Audio Realtime1-Mini Thinker)
  /tts/*     -> http://127.0.0.1:8005/*  (Qwen3-TTS 1.7B CustomVoice)
  /atd/*     -> http://127.0.0.1:9300/*  (Fish Audio Realtime1-Mini ATD, HTTP + WebSocket)
  /health    -> Aggregate health status across all three services
"""

from __future__ import annotations

import asyncio
import os

import aiohttp
from aiohttp import WSMsgType, web

UPSTREAMS = {
    "thinker": os.environ.get("THINKER_URL", "http://127.0.0.1:8003"),
    "tts": os.environ.get("TTS_URL", "http://127.0.0.1:8005"),
    "atd": os.environ.get("ATD_URL", "http://127.0.0.1:9300"),
}

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
}


def _filter_headers(headers: aiohttp.typedefs.LooseHeaders) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP_HEADERS}


async def _check_upstream(session: aiohttp.ClientSession, name: str, base_url: str) -> tuple[str, bool]:
    path = "/v1/models" if name == "thinker" else "/health"
    try:
        async with session.get(f"{base_url}{path}", timeout=aiohttp.ClientTimeout(total=3)) as resp:
            return name, resp.status == 200
    except Exception:
        return name, False


async def health_handler(request: web.Request) -> web.Response:
    session: aiohttp.ClientSession = request.app["http_client"]
    results = await asyncio.gather(
        *(_check_upstream(session, name, url) for name, url in UPSTREAMS.items())
    )
    status_map = dict(results)
    all_ok = all(status_map.values())
    return web.json_response(
        {"ok": all_ok, "services": status_map},
        status=200 if all_ok else 503,
    )


async def _proxy_websocket(request: web.Request, target_url: str) -> web.WebSocketResponse:
    ws_server = web.WebSocketResponse()
    await ws_server.prepare(request)

    session: aiohttp.ClientSession = request.app["http_client"]
    async with session.ws_connect(target_url) as ws_client:

        async def client_to_upstream() -> None:
            async for msg in ws_server:
                if msg.type == WSMsgType.TEXT:
                    await ws_client.send_str(msg.data)
                elif msg.type == WSMsgType.BINARY:
                    await ws_client.send_bytes(msg.data)
                elif msg.type == WSMsgType.CLOSE:
                    await ws_client.close()
                    break

        async def upstream_to_client() -> None:
            async for msg in ws_client:
                if msg.type == WSMsgType.TEXT:
                    await ws_server.send_str(msg.data)
                elif msg.type == WSMsgType.BINARY:
                    await ws_server.send_bytes(msg.data)
                elif msg.type == WSMsgType.CLOSE:
                    await ws_server.close()
                    break

        await asyncio.gather(client_to_upstream(), upstream_to_client(), return_exceptions=True)

    return ws_server


async def _proxy_http(request: web.Request, target_url: str) -> web.StreamResponse:
    session: aiohttp.ClientSession = request.app["http_client"]
    body = await request.read()
    headers = _filter_headers(request.headers)

    async with session.request(
        method=request.method,
        url=target_url,
        headers=headers,
        data=body if body else None,
        timeout=aiohttp.ClientTimeout(total=None),
    ) as upstream_resp:
        response = web.StreamResponse(
            status=upstream_resp.status,
            headers=_filter_headers(upstream_resp.headers),
        )
        await response.prepare(request)

        async for chunk in upstream_resp.content.iter_any():
            await response.write(chunk)

        await response.write_eof()
        return response


async def proxy_handler(request: web.Request) -> web.StreamResponse:
    service = request.match_info["service"]
    if service not in UPSTREAMS:
        raise web.HTTPNotFound(text=f"Unknown service: {service}")

    tail = request.match_info.get("tail", "")
    query = f"?{request.query_string}" if request.query_string else ""
    target_url = f"{UPSTREAMS[service]}/{tail}{query}"

    if request.headers.get("Upgrade", "").lower() == "websocket":
        return await _proxy_websocket(request, target_url)
    return await _proxy_http(request, target_url)


async def on_startup(app: web.Application) -> None:
    app["http_client"] = aiohttp.ClientSession()


async def on_cleanup(app: web.Application) -> None:
    await app["http_client"].close()


def create_app() -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/health", health_handler)
    app.router.add_route("*", "/{service}/{tail:.*}", proxy_handler)
    return app


if __name__ == "__main__":
    port = int(os.environ.get("GATEWAY_PORT", "8000"))
    web.run_app(create_app(), host="0.0.0.0", port=port)
