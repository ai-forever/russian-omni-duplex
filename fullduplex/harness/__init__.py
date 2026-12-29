"""Function definitions and execution for a voice session."""

import asyncio
import inspect

import requests

from . import knowledge
from .public_tools import PublicTools, ResultCache
from .routes import RateLimit, RouteClient


def function(name, description, required=(), **properties):
    fields = {k: {"type": v} if isinstance(v, str) else v for k, v in properties.items()}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": fields,
                "required": list(required),
                "additionalProperties": False,
            },
        },
    }


class Builtin:
    definitions = PublicTools.definitions + [
        function(
            "knowledge__solve_math",
            "Для решения уравнения всегда выбирай operation=solve, включая просьбу показать "
            "график. solve возвращает и корни, и график. Для графика без решения выбирай "
            "operation=plot. Используй x, явное умножение и числовые границы x_min и x_max.",
            ["expression"],
            expression="string",
            operation={"enum": ["solve", "plot"], "type": "string"},
            x_min="number",
            x_max="number",
        ),
        function(
            "knowledge__right_triangle",
            "Вычислить стороны и углы прямоугольного треугольника. c — гипотенуза.",
            a="number",
            b="number",
            c="number",
            angle_a_degrees="number",
            unit="string",
        ),
        function("knowledge__wiki_lookup", "Найти статью в Википедии.", ["query"], query="string"),
        function(
            "routes__plan_route",
            "Построить маршрут по адресам пешком, на велосипеде или на машине. "
            "На просьбу о метро ответь «Маршруты метро пока недоступны».",
            ["origin", "destination"],
            origin="string",
            destination="string",
            city="string",
            mode={"type": "string", "enum": ["driving", "walking", "cycling"]},
            via={"type": "array", "items": {"type": "string"}, "maxItems": 2},
        ),
    ]

    def __init__(self):
        self.cache = ResultCache()
        self.rate_limit = RateLimit()

    def execute(self, name, args):
        if not isinstance(args, dict) or not isinstance(name, str):
            raise ValueError("Expected a tool name and argument object")
        if name == "get_weather":

            async def lookup():
                tools = PublicTools(cache=self.cache)
                try:
                    return await tools.execute(name, args)
                finally:
                    await tools.close()

            return asyncio.run(lookup())
        if name == "routes__plan_route":

            async def route():
                client = RouteClient(limit=self.rate_limit)
                try:
                    return await client.route(**args)
                except TypeError as exc:
                    raise ValueError("Invalid route arguments") from exc
                finally:
                    await client.close()

            return asyncio.run(route())
        fn = {
            "knowledge__solve_math": knowledge.solve_math,
            "knowledge__right_triangle": knowledge.right_triangle,
            "knowledge__wiki_lookup": knowledge.wiki_lookup,
        }.get(name)
        if fn is None:
            raise ValueError("Unknown tool")
        try:
            inspect.signature(fn).bind(**args)
            result = fn(**args)
        except TypeError as exc:
            raise ValueError("Invalid tool arguments") from exc
        return asyncio.run(result) if inspect.isawaitable(result) else result


class Remote:
    """Connect to a trusted tool catalog supplied by the server operator."""

    def __init__(self, url):
        self.url = url.rstrip("/")
        response = requests.get(self.url + "/tools", timeout=5)
        response.raise_for_status()
        self.definitions = response.json()["definitions"]

    def execute(self, name, args):
        response = requests.post(
            self.url + "/execute", json={"name": name, "arguments": args}, timeout=30
        )
        response.raise_for_status()
        data = response.json()
        if not data.get("ok"):
            raise RuntimeError("Tool failed")
        return data["result"]
