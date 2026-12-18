from __future__ import annotations

import asyncio
import contextlib
from datetime import datetime

import aiohttp
from aiohttp import web

from backend import research
from backend.activity import ActivityLog
from backend.research import Researcher, Search, history_result, today_text
from backend.session import SEARCH_PROMISE

NOW = datetime(2026, 12, 17, 9, 30)


def test_search_promise_pattern():
    for promise in ["Let me look that up.", "Sure, let me pull up the latest headlines for you.",
                    "Let me search for recent AI news for you.", "I'll check the latest numbers."]:
        assert SEARCH_PROMISE.search(promise), promise
    for other in ["Yes, I can search the web for recent news.", "Let me think about that.",
                  "Good question, the train is cheaper."]:
        assert not SEARCH_PROMISE.search(other), other


def test_today_text():
    assert today_text(NOW) == "Thursday, December 17, 2026"


async def _with_brave(handler, body):
    app = web.Application()
    app.router.add_get("/res/v1/{kind}/search", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        async with aiohttp.ClientSession() as http:
            return await body(http, f"http://127.0.0.1:{port}/res/v1/{{kind}}/search")
    finally:
        await runner.cleanup()


def _web_hit(n, age="2026-12-16T10:00:00"):
    return {"title": f"Story {n}", "url": f"https://www.site{n}.com/a", "description": f"Snippet {n}.",
            "page_age": age, "extra_snippets": ["More."]}


def test_planner_choice_follows_the_keys():
    assert Researcher(None, "b", gemini_key="g", anthropic_key="a").planner == "gemini"
    assert Researcher(None, "b", anthropic_key="a").planner == "anthropic"
    assert Researcher(None, "b").planner == "none"
    assert Researcher(None, "b", gemini_key="g", anthropic_key="a", planner="anthropic").plan_model \
        == "claude-haiku-5-5"
    assert Researcher(None, "b", gemini_key="g").plan_model == "gemini-3.1-flash-lite"
    assert not Researcher(None, "b", gemini_key="g").can_answer


def test_planned_queries_fall_back_from_news_and_dedupe_results():
    calls = []

    async def brave(request):
        calls.append((request.match_info["kind"], dict(request.query)))
        if request.match_info["kind"] == "news":
            return web.json_response({"error": "OPTION_NOT_IN_PLAN"}, status=400)
        n = len(calls)
        return web.json_response({"web": {"results": [_web_hit(n), _web_hit(1)]}})

    systems = []

    async def body(http, url):
        researcher = Researcher(http, "key", gemini_key="g", now=lambda: NOW, brave_url=url)

        async def plan(system, content):
            systems.append(system)
            return {"searches": [{"query": "AI model release December 2026", "kind": "news", "freshness": "week"},
                                 {"query": "OpenAI announcement", "kind": "web", "freshness": "any"},
                                 {"query": "third is dropped", "kind": "web", "freshness": "any"}]}

        researcher._plan_gemini = plan
        result = await researcher.run({"question": "the latest AI news this week"})
        return researcher, result

    researcher, result = asyncio.run(_with_brave(brave, body))
    assert not researcher.news_available
    kinds = [kind for kind, _ in calls]
    assert kinds.count("news") == 1 and kinds.count("web") == 2
    retried = [q for kind, q in calls if kind == "web" and q["q"].startswith("AI model")][0]
    assert retried["freshness"] == "pw"
    assert all("freshness" not in q for _, q in calls if q["q"] == "OpenAI announcement")
    assert "Today is Thursday, December 17, 2026" in systems[0]
    assert result["queries"] == ["AI model release December 2026", "OpenAI announcement"]
    sites = [r["site"] for r in result["results"]]
    assert sorted(sites) == ["site1.com", "site2.com", "site3.com"]  # the shared hit appears once
    assert result["results"][0]["date"] == "2026-12-16"
    assert result["today"] == "Thursday, December 17, 2026" and result["question"] == "the latest AI news this week"
    assert len(result["sources"]) == 3


def test_without_planner_keys_the_request_is_one_web_query():
    seen = []

    async def brave(request):
        seen.append(dict(request.query))
        return web.json_response({"web": {"results": [_web_hit(1, age=None) | {"age": "3 days ago"}]}})

    async def body(http, url):
        return await Researcher(http, "key", now=lambda: NOW, brave_url=url).run({"question": " AI  news "})

    result = asyncio.run(_with_brave(brave, body))
    assert seen[0]["q"] == "AI news" and "freshness" not in seen[0]
    assert result["results"][0]["date"] == "3 days ago" and result["results"][0]["site"] == "site1.com"
    assert result["sources"] == [{"title": "Story 1", "url": "https://www.site1.com/a"}]


def test_planning_failure_still_searches_with_the_request():
    async def brave(request):
        return web.json_response({"web": {"results": []}})

    async def body(http, url):
        researcher = Researcher(http, "key", anthropic_key="a", now=lambda: NOW, brave_url=url)

        async def plan(*_args):
            raise TimeoutError

        researcher._plan_anthropic = plan
        assert await researcher._plan("weather in Osaka", "today") == [Search("weather in Osaka")]
        return await researcher.run({"question": "weather in Osaka"})

    result = asyncio.run(_with_brave(brave, body))
    assert result["results"] == [] and result["sources"] == []


class _FakeStream:
    def __init__(self, parts):
        self.text_stream = self._texts(parts)

    @staticmethod
    async def _texts(parts):
        for part in parts:
            yield part


class _FakeAnthropic:
    def __init__(self, parts):
        self.parts, self.calls = parts, []
        self.messages = self

    @contextlib.asynccontextmanager
    async def stream(self, **kwargs):
        self.calls.append(kwargs)
        yield _FakeStream(self.parts)


def test_answer_streams_from_results_with_persona_and_activity(monkeypatch):
    fake = _FakeAnthropic(["[neutral] On December sixteenth, ", "Site1 reported a release."])
    monkeypatch.setattr(research, "_anthropic", lambda key: fake)
    events = []

    async def emit(event):
        events.append(event)

    async def run():
        researcher = Researcher(None, "key", anthropic_key="a", now=lambda: NOW)
        result = {"today": "Thursday, December 17, 2026", "question": "AI news this week",
                  "results": [{"title": "Story 1", "url": "u", "site": "site1.com", "date": "2026-12-16",
                               "snippet": "A release."}]}
        tool = ActivityLog(emit).new("tool", reply=2)
        context = {"system": "PERSONA AND RULES", "said": "Let me look that up.", "earlier": ["[neutral] Hi."]}
        return [d async for d in researcher.answer(result, context, tool)]

    assert asyncio.run(run()) == ["[neutral] On December sixteenth, ", "Site1 reported a release."]
    call = fake.calls[0]
    assert call["model"] == "claude-haiku-5-5" and call["thinking"] == {"type": "disabled"}
    assert call["system"].startswith("PERSONA AND RULES\n\n")
    assert "Today is Thursday, December 17, 2026" in call["system"]
    assert '"Let me look that up."' in call["system"]
    content = call["messages"][0]["content"]
    assert "AI news this week" in content and "[1] Story 1" in content and "Date: 2026-12-16" in content
    assert "- [neutral] Hi." in content
    phases = [(e["kind"], e["phase"]) for e in events]
    assert phases == [("answer", "start"), ("answer", "first"), ("answer", "end")]
    assert events[0]["reply"] == 2 and events[-1]["detail"] == {"chars": 58}


def test_history_keeps_a_compact_copy():
    result = {"today": "T", "question": "Q", "queries": ["q"], "sources": [{"url": "u"}],
              "results": [{"title": f"t{i}", "url": "u", "site": "s", "date": "d", "snippet": "x" * 500}
                          for i in range(8)]}
    kept = history_result(result)
    assert kept["question"] == "Q" and len(kept["results"]) == 6
    assert kept["results"][0] == {"title": "t0", "source": "s", "date": "d", "snippet": "x" * 200}
    assert "sources" not in kept and history_result({"error": "x"}) == {"error": "x"}


def test_research_steps_report_as_children_of_the_tool_activity():
    events = []

    async def emit(event):
        events.append(event)

    async def brave(request):
        return web.json_response({"results": [_web_hit(1)]})

    async def body(http, url):
        researcher = Researcher(http, "key", gemini_key="g", now=lambda: NOW, brave_url=url)

        async def plan(system, content):
            return {"searches": [{"query": "AI news December 2026", "kind": "news", "freshness": "week"}]}

        researcher._plan_gemini = plan
        tool = ActivityLog(emit).new("tool", reply=3)
        async with tool.span():
            tool.enter()
            await researcher.run({"question": "AI news"})

    asyncio.run(_with_brave(brave, body))
    starts = {e["kind"]: e for e in events if e["phase"] == "start"}
    assert [e["kind"] for e in events if e["phase"] == "start"] == ["tool", "plan", "search"]
    tool_id = starts["tool"]["id"]
    assert all(starts[k]["parent"] == tool_id and starts[k]["reply"] == 3 for k in ("plan", "search"))
    assert starts["plan"]["detail"]["provider"] == "gemini"
    assert starts["search"]["detail"] == {"query": "AI news December 2026", "kind": "news", "freshness": "week"}
    ends = {e["id"]: e for e in events if e["phase"] == "end"}
    assert ends[starts["plan"]["id"]]["detail"]["searches"][0]["query"] == "AI news December 2026"
    assert ends[starts["search"]["id"]]["detail"] == {"results": 1}


def test_slow_gemini_plan_is_backed_up_by_haiku(monkeypatch):
    monkeypatch.setattr(research, "HEDGE_AFTER_S", 0.05)
    calls = []

    def planner(name, delay, error=None):
        async def plan(system, content):
            calls.append(name)
            await asyncio.sleep(delay)
            if error:
                raise error
            return {"searches": [{"query": name, "kind": "web", "freshness": "any"}]}
        return plan

    async def run(gemini, haiku):
        calls.clear()
        researcher = Researcher(None, "key", gemini_key="g", anthropic_key="a", now=lambda: NOW)
        researcher._plan_gemini, researcher._plan_anthropic = gemini, haiku
        return await researcher._ask_planner("system", "content")

    plan, used = asyncio.run(run(planner("gemini", 0.0), planner("haiku", 0.0)))
    assert used == "gemini" and calls == ["gemini"]  # fast Gemini: Haiku is never asked
    plan, used = asyncio.run(run(planner("gemini", 1.0), planner("haiku", 0.1)))
    assert used == "anthropic" and plan["searches"][0]["query"] == "haiku" and calls == ["gemini", "haiku"]
    plan, used = asyncio.run(run(planner("gemini", 0.0, TimeoutError()), planner("haiku", 0.0)))
    assert used == "anthropic"
    plan, used = asyncio.run(run(planner("gemini", 0.2), planner("haiku", 0.0, RuntimeError("down"))))
    assert used == "gemini"  # Haiku failed, the slow Gemini plan still counts


def test_followup_reads_cached_article_and_searches_for_missing_details(monkeypatch):
    async def run():
        researcher = Researcher(None, "key", anthropic_key="a", now=lambda: NOW)
        original = {"source_id": "original", "title": "Agent launch", "url": "https://example.com/launch",
                    "site": "example.com", "date": "", "snippet": "New agent"}
        researcher.sources["original"] = original
        calls = []

        async def decision(system, data, schema):
            if schema is research.SELECT_SCHEMA:
                return {"source_ids": ["original"]}
            calls.append("assess")
            if calls.count("assess") == 1:
                return {"status": "needs_search", "query": "agent API documentation", "missing": "API"}
            return {"status": "answered", "query": "", "missing": ""}

        async def article(source):
            calls.append(source["url"])
            return {"text": "API documentation" if "docs" in source["url"] else "Agent launch"}

        async def search(searches):
            calls.append(searches[0].query)
            return [{"title": "API docs", "url": "https://example.com/docs", "site": "example.com",
                     "date": "", "snippet": "API access"}]

        researcher._research_decision = decision
        researcher._article = article
        researcher._search_all = search
        result = await researcher.read_article({"question": "Can developers use the agent API?"})
        assert result["assessment"]["status"] == "answered"
        assert [e["text"] for e in result["evidence"]] == ["Agent launch", "API documentation"]
        assert "agent API documentation" in calls
        assert len(result["sources"]) == 2

    asyncio.run(run())


def test_article_parser_and_public_url_guard():
    from backend.article import extract_html, fetch_article
    assert extract_html("<nav>Navigation</nav><article><h1>Title</h1><p>Content</p></article>") == "Title\nContent"

    async def run():
        try:
            await fetch_article("http://127.0.0.1/private")
        except ValueError:
            return
        raise AssertionError("private URL accepted")

    asyncio.run(run())


def test_resolved_followup_uses_third_search_result_and_links_passage(monkeypatch):
    async def run():
        researcher = Researcher(None, "key", anthropic_key="a", planner="none")
        resolved = "Does Example Agent offer a developer API?"
        attempts = []

        async def search(searches):
            attempts.append(searches[0].query)
            return [research._result(_web_hit(i)) for i in (1, 2, 3)]

        async def decide(system, data, schema):
            if schema is research.SELECT_SCHEMA:
                if data["conversation"]:
                    return {"source_ids": [], "resolved_question": resolved}
                return {"source_ids": [data["sources"][2]["source_id"]], "resolved_question": resolved}
            return {"status": "answered", "missing": "", "query": ""}

        async def fetch(url):
            assert "site3.com" in url
            return {"text": "x" * 15000 + " Developer API provided."}

        monkeypatch.setattr(research, "fetch_article", fetch)
        researcher._search_all = search
        researcher._research_decision = decide
        result = await researcher.read_article({"question": "What about its API?"},
                                               {"earlier_turns": [{"assistant_heard": "Example Agent"}]})
        assert attempts == [resolved]
        assert "Developer API" in result["evidence"][0]["text"]
        assert result["evidence"][0]["source_id"] in research.numbered(result["results"])

    asyncio.run(run())


def test_failed_fetch_is_retried_and_concurrent_calls_share_success(monkeypatch):
    attempts = []

    async def fetch(url):
        attempts.append(url)
        await asyncio.sleep(0)
        if len(attempts) == 1:
            raise TimeoutError
        return {"text": "Real content"}

    async def run():
        researcher = Researcher(None, "key")
        source = research._result(_web_hit(1)) | {"source_id": "s1"}
        assert not (await researcher._article(source))["text"]
        articles = await asyncio.gather(researcher._article(source), researcher._article(source))
        assert all(a["text"] == "Real content" for a in articles)
        assert len(attempts) == 2

    monkeypatch.setattr(research, "fetch_article", fetch)
    asyncio.run(run())


def test_large_history_keeps_article_references():
    import json
    from backend.article import extract_html

    assert extract_html("<main>Clutter<article>Report<aside>More</aside></article></main>") == "Report"
    sources = [research._result(_web_hit(i)) | {"source_id": str(i), "snippet": "<" * 700} for i in range(6)]
    kept = history_result({"question": "<" * 500, "results": sources, "mode": "detail",
                           "evidence": [{"source_id": "0", "text": "<" * 400}]})
    assert len(json.dumps(kept).replace("<", "\\u003c")) <= 2000
    assert [r["source_id"] for r in kept["results"]] == [str(i) for i in range(6)]
