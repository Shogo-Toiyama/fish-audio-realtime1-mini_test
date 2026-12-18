"""Password login for the web page and the Modal proxy-auth headers."""

import asyncio

from aiohttp import ClientSession, CookieJar, web

from backend.config import Settings
from backend.server import make_app


def run_app(tmp_path, settings, check):
    async def go():
        runner = web.AppRunner(make_app(settings, fake=True, runs=tmp_path))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        base = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        try:
            async with ClientSession(cookie_jar=CookieJar(unsafe=True)) as http:
                await check(http, base)
        finally:
            await runner.cleanup()

    asyncio.run(go())


def test_login_gates_api_and_websocket_but_not_the_page(tmp_path):
    async def check(http, base):
        assert (await http.get(base + "/")).status == 200  # the orb page shows behind the prompt
        assert (await http.get(base + "/static/app.js")).status == 200
        assert await (await http.get(base + "/api/auth")).json() == {"required": True, "authenticated": False}
        for path in ("/api/config", "/api/prompts", "/ws"):
            assert (await http.get(base + path)).status == 401
        assert (await http.post(base + "/api/hangup")).status == 401
        bad = await http.post(base + "/login", json={"password": "nope"})
        assert bad.status == 401 and "fish_session" not in bad.cookies
        assert (await http.get(base + "/api/config")).status == 401
        ok = await http.post(base + "/login", json={"password": "s3cret"})
        assert ok.status == 200 and "HttpOnly" in ok.headers["Set-Cookie"]
        assert await (await http.get(base + "/api/auth")).json() == {"required": True, "authenticated": True}
        assert (await http.get(base + "/api/config")).status == 200
        async with http.ws_connect(base + "/ws") as ws:
            assert (await ws.receive_json())["type"] == "ready"

    run_app(tmp_path, Settings(app_password="s3cret"), check)


def test_no_password_leaves_the_page_open(tmp_path):
    async def check(http, base):
        assert (await http.get(base + "/api/config")).status == 200
        assert (await http.get(base + "/api/auth")).status == 200

    run_app(tmp_path, Settings(app_password=""), check)


def test_modal_headers_only_when_both_parts_are_set():
    assert Settings(modal_proxy_key="wk-1", modal_proxy_secret="ws-1").modal_headers == {
        "Modal-Key": "wk-1", "Modal-Secret": "ws-1"}
    assert Settings(modal_proxy_key="wk-1", modal_proxy_secret="").modal_headers == {}
