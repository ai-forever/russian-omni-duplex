"""Validate model requests against the session catalog before invoking a tool."""

import json
import random
import uuid
from concurrent.futures import Future
from threading import BoundedSemaphore, Thread

import jsonschema

# A cancelled synchronous call can still be waiting on its own network timeout.
# Bound outstanding work across sessions. Only the Thinker thread publishes results.
_slots = BoundedSemaphore(4)


def _execute(executor, name, args, cancelled):
    if not _slots.acquire(blocking=False):
        raise RuntimeError("Too many outstanding tool requests")
    result = Future()

    def invoke():
        try:
            if not cancelled():
                result.set_result(executor.execute(name, args))
            else:
                result.cancel()
        except Exception as exc:
            result.set_exception(exc)
        finally:
            _slots.release()

    try:
        Thread(target=invoke, daemon=True).start()
    except RuntimeError:
        _slots.release()
        raise
    while not cancelled():
        try:
            return result.result(timeout=0.05)
        except TimeoutError:
            if result.done():
                return result.result()


def _encode(data):
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False)
    if len(encoded) <= 6000:
        return encoded
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        items = [
            {
                key: str(item[key])[:900]
                for key in ("title", "instructions", "snippet")
                if key in item
            }
            for item in data["items"][:3]
            if isinstance(item, dict)
        ]
        summary = {k: data[k] for k in ("offset", "next_offset", "total") if k in data}
        encoded = json.dumps(dict(summary, items=items, truncated=True), ensure_ascii=False)
        if len(encoded) <= 6000:
            return encoded
    return '{"error":"Результат слишком большой. Уточните запрос."}'


class Tools:
    def __init__(self, executor, notify, fillers=None):
        self.executor = executor
        self.notify = notify or (lambda event: None)
        self.definitions = executor.definitions if executor else []
        self.schemas = {
            t["function"]["name"]: t["function"]["parameters"] for t in self.definitions
        }
        if fillers is not None and not isinstance(fillers, dict):
            raise TypeError("Expected a mapping from tool names to filler phrases")
        self.fillers = {}
        for name, phrases in (fillers or {}).items():
            if name != "*" and name not in self.schemas:
                raise ValueError(f"Unknown tool in fillers: {name}")
            if not isinstance(phrases, list) or not all(
                isinstance(s, str) and s.strip() for s in phrases
            ):
                raise ValueError(f"Expected a list of non-empty phrases for {name}")
            self.fillers[name] = tuple(dict.fromkeys(s.strip() for s in phrases))
        self.previous = None

    def filler(self, name):
        if not isinstance(name, str) or name not in self.schemas:
            return ""
        specific = self.fillers.get(name, ())
        common = self.fillers.get("*", ())
        pool = specific if specific and (not common or random.random() < 2 / 3) else common
        if not pool:
            return ""
        choices = [phrase for phrase in pool if phrase != self.previous]
        if not choices:
            choices = [phrase for phrase in specific + common if phrase != self.previous]
        self.previous = random.choice(choices or pool)
        return self.previous

    def run(self, calls, seen, history, cancelled):
        self.execute(self.prepare(calls), seen, history, cancelled)

    def prepare(self, calls):
        if not self.executor or len(calls) > 5:
            raise ValueError("Unexpected tool requests")
        requests = []
        for call in calls:
            name, args = call.get("name"), call.get("arguments")
            if not isinstance(name, str) or name not in self.schemas or not isinstance(args, dict):
                raise ValueError("Unsupported tool call")
            if call.get("id") is not None and not isinstance(call["id"], str):
                raise ValueError("Invalid tool request ID")
            schema = self.schemas[name]
            # Treat null as omission only for optional fields with a non-nullable type.
            args = args.copy()
            for key, field in schema.get("properties", {}).items():
                kind = field.get("type") if isinstance(field, dict) else None
                if (
                    isinstance(kind, str)
                    and kind != "null"
                    and key not in schema.get("required", ())
                    and args.get(key) is None
                ):
                    args.pop(key, None)
            try:
                jsonschema.validate(args, schema)
            except jsonschema.ValidationError:
                raise ValueError("Invalid tool arguments") from None
            requests.append(
                {
                    "type": "function",
                    "id": call.get("id") or uuid.uuid4().hex,
                    "function": {
                        "name": name,
                        "arguments": json.dumps(
                            args, ensure_ascii=False, sort_keys=True, allow_nan=False
                        ),
                    },
                }
            )
        if len({request["id"] for request in requests}) != len(requests):
            raise ValueError("Duplicate tool request ID")
        return requests

    def execute(self, requests, seen, history, cancelled):
        exchange = [{"role": "assistant", "content": "", "tool_calls": requests}]
        for request in requests:
            fn = request["function"]
            key = (fn["name"], fn["arguments"])
            if key not in seen:
                if cancelled():
                    return
                args = json.loads(fn["arguments"])
                info = {"id": request["id"], "name": fn["name"], "arguments": args}
                self.notify({"type": "tool.start", **info})
                try:
                    value = _execute(self.executor, fn["name"], args, cancelled)
                    data = (
                        {k: v for k, v in value.items() if not k.startswith("_")}
                        if isinstance(value, dict)
                        else value
                    )
                    encoded = _encode(data)
                    public = (
                        dict(data, _view=value["_view"])
                        if isinstance(value, dict) and "_view" in value
                        else data
                    )
                    event = {"type": "tool.result", **info, "result": public}
                except Exception:
                    encoded = '{"error":"Не удалось выполнить запрос."}'
                    event = {"type": "tool.error", **info}
                if cancelled():
                    self.notify({"type": "tool.error", **info, "cancelled": True})
                    return
                seen[key] = encoded
                self.notify(event)
            exchange.append({"role": "tool", "tool_call_id": request["id"], "content": seen[key]})
        if not cancelled():
            history.extend(exchange)
