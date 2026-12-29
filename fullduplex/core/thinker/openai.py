"""Streaming Chat Completions transport. Credentials belong to this client only."""

import json
import os

from .transport import HostedSettings, Transport


class OpenAI(Transport):
    def __init__(self, url, model, settings=None):
        settings = settings or HostedSettings(
            key=os.getenv("THINKER_API_KEY"), proxy=os.getenv("THINKER_PROXY_URL")
        )
        super().__init__(url, model, settings)
        if settings.key:
            self.http.headers["Authorization"] = "Bearer " + settings.key

    def stream(self, messages, tools, cancelled):
        body = {"messages": messages, "max_tokens": 240}
        if tools:
            body["tools"] = tools
        calls = {}
        finish = None
        for choice in self.events("/chat/completions", body, cancelled):
            delta = choice.get("delta") or {}
            finish = choice.get("finish_reason") or finish
            if delta.get("content"):
                yield delta["content"]
            for part in delta.get("tool_calls") or []:
                if not isinstance(part, dict) or not isinstance(part.get("function") or {}, dict):
                    raise ValueError("Invalid tool call fragment")
                call = calls.setdefault(part["index"], {"id": "", "name": "", "arguments": ""})
                call["id"] += part.get("id") or ""
                for key in ("name", "arguments"):
                    call[key] += (part.get("function") or {}).get(key) or ""
        if cancelled():
            return
        if bool(calls) != (finish == "tool_calls"):
            raise ValueError("Unfinished tool call")
        for index in sorted(calls):
            call = calls[index]
            yield {
                "id": call["id"],
                "name": call["name"],
                "arguments": json.loads(call["arguments"]),
            }
