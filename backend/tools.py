"""Backend-owned tool definitions and execution."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from .activity import NULL, Activity
from .research import Researcher, history_result

CALL = re.compile(r"<tool_call>\s*<function=([a-zA-Z0-9_-]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S)
ARGUMENT = re.compile(r"\s*<parameter=([a-zA-Z0-9_-]+)>\s*(.*?)\s*</parameter>", re.S)
SEARCH_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 300}},
    "required": ["query"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable[[dict], Awaitable[dict]]
    preamble: str = "Let me check that."
    timeout_s: float = 10.0
    # Optional: speak the answer from the result directly (text deltas starting with an emotion tag),
    # instead of a second Thinker request. Called as answer(result, context, parent_activity).
    answer: Callable[..., AsyncIterator[str]] | None = None
    # Optional: the part of a result worth keeping in the call history.
    history: Callable[[dict], dict] | None = None
    # Optional: prepare connections ahead of a call (called at call start and when the caller speaks).
    warm: Callable[[], Awaitable[None]] | None = None

    run_with_context: Callable[[dict, dict], Awaitable[dict]] | None = None

    def definition(self) -> dict:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.parameters,
        }}


@dataclass
class ToolJob:
    xml: str
    tool: Tool
    task: asyncio.Task[dict]
    delivered: bool = False
    orphaned: bool = False
    activity: Activity = NULL


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self.tools = {tool.name: tool for tool in tools}

    async def warm(self) -> None:
        await asyncio.gather(*(tool.warm() for tool in self.tools.values() if tool.warm), return_exceptions=True)

    def definitions(self) -> list[dict]:
        return [tool.definition() for tool in self.tools.values()]

    def resolve(self, xml: str) -> tuple[Tool, dict]:
        match = CALL.fullmatch(xml.strip())
        if not match or "<|" in xml:
            raise ValueError("Invalid tool call")
        name, body = match.groups()
        if name not in self.tools:
            raise ValueError("Unknown tool")
        tool = self.tools[name]
        args: dict = {}
        pos = 0
        while pos < len(body):
            parameter = ARGUMENT.match(body, pos)
            if not parameter:
                raise ValueError("Invalid tool arguments")
            key, raw = parameter.groups()
            if key in args or re.search(r"</?(?:tool_call|function|parameter)(?:[=>])", raw):
                raise ValueError("Invalid tool arguments")
            schema = tool.parameters.get("properties", {}).get(key, {})
            if schema.get("type") == "string" and not raw.startswith('"'):
                args[key] = raw
            else:
                try:
                    args[key] = json.loads(raw)
                except json.JSONDecodeError:
                    args[key] = raw
            pos = parameter.end()
        try:
            Draft202012Validator(tool.parameters).validate(args)
        except ValidationError as exc:
            raise ValueError("Tool arguments did not match the schema") from exc
        return tool, args


RESEARCH_SCHEMA = {
    "type": "object",
    "properties": {"question": {
        "type": "string", "minLength": 1, "maxLength": 500,
        "description": "What to find out, as one self-contained sentence with the topic, names and time frame "
                       "the caller means (for example: the most important AI model announcements this week).",
    }},
    "required": ["question"],
    "additionalProperties": False,
}
RESEARCH_SCHEMA["properties"]["depth"] = {"type": "string", "enum": ["summary", "detail"]}
ARTICLE_SCHEMA = {"type": "object", "properties": {"question": RESEARCH_SCHEMA["properties"]["question"], "source_id": {"type": "string", "maxLength": 64}}, "required": ["question"], "additionalProperties": False}


def web_search(researcher: Researcher) -> Tool:
    return Tool(
        "web_search",
        "Search the web for current or recent information (news, events, releases, prices, schedules) and "
        "return a short dated brief with sources. Describe what you need; the search queries are written for you.",
        RESEARCH_SCHEMA, researcher.run, "Good question.", timeout_s=30.0,
        answer=researcher.answer if researcher.can_answer else None, history=history_result,
        warm=researcher.warm, run_with_context=researcher.run,
    )


def read_article(researcher: Researcher) -> Tool:
    return Tool("read_article", "Read relevant articles and research follow-up questions from earlier searches.",
                ARTICLE_SCHEMA, researcher.read_article, "Good question.", timeout_s=30.0,
                answer=researcher.answer if researcher.can_answer else None, history=history_result,
                run_with_context=researcher.read_article)
