"""GigaChat API with renewable access tokens and text-only function calls."""

import json
import time
import uuid

import requests

from .transport import Transport

API = "https://api.giga.chat/v1"
OAUTH = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"


def _messages(history):
    result = []
    for msg in history:
        content = msg.get("content") or ""
        if not isinstance(content, str):
            raise TypeError("GigaChat requires text messages")
        if calls := msg.get("tool_calls"):
            (call,) = calls
            fn = call["function"]
            result.append(
                {
                    "role": "assistant",
                    "content": content,
                    "function_call": {"name": fn["name"], "arguments": json.loads(fn["arguments"])},
                    "functions_state_id": call["id"],
                }
            )
        elif msg["role"] == "tool":
            name = result[-1]["function_call"]["name"]
            result.append({"role": "function", "name": name, "content": content})
        else:
            result.append({"role": msg["role"], "content": content})
    return result


class GigaChat(Transport):
    def __init__(self, model, settings):
        if not settings or not settings.key or not settings.scope:
            raise ValueError("GigaChat requires an authorization key and scope")
        super().__init__(API, model, settings)
        if settings.verify_tls is False:
            self.http.verify = False
        self.settings = settings
        self.expires = 0

    def _authorize(self):
        if time.time() + 60 < self.expires:
            return
        try:
            with self.http.post(
                OAUTH,
                data={"scope": self.settings.scope},
                headers={
                    "Authorization": "Basic " + self.settings.key,
                    "RqUID": str(uuid.uuid4()),
                    "Accept": "application/json",
                },
                timeout=(5, 15),
                allow_redirects=False,
            ) as response:
                if response.status_code != 200:
                    raise RuntimeError(
                        f"GigaChat authorization returned HTTP {response.status_code}"
                    )
                data = response.json()
                token = data["access_token"]
                expires = int(data["expires_at"])
        except (requests.RequestException, ValueError, KeyError, TypeError):
            raise RuntimeError("GigaChat authorization failed") from None
        if not isinstance(token, str) or not token:
            raise RuntimeError("Missing GigaChat access token")
        self.expires = expires / 1000 if expires > 10**12 else expires
        self.http.headers["Authorization"] = "Bearer " + token

    def stream(self, messages, tools, cancelled):
        body = {"messages": _messages(messages), "max_tokens": 240, "function_call": "none"}
        if tools:
            body.update(functions=[tool["function"] for tool in tools], function_call="auto")
        if cancelled():
            return
        self._authorize()
        call = finish = None
        for choice in self.events("/chat/completions", body, cancelled):
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            if delta.get("content"):
                yield delta["content"]
            if fn := delta.get("function_call"):
                call = {
                    "id": delta["functions_state_id"],
                    "name": fn["name"],
                    "arguments": fn["arguments"],
                }
        if call and not cancelled():
            if finish != "function_call":
                raise ValueError("Unfinished tool call")
            yield call
