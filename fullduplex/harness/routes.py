"""Address/coordinate routing through Photon and profile-specific OSRM servers.

Only operator-configured endpoints are used. One shared process rate-limits
provider requests across model/browser sessions. Query results are never cached.
"""

import asyncio
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from threading import Lock
from urllib.parse import urlencode, urlsplit

import aiohttp

MODES = {
    "driving": ("car", "На машине"),
    "walking": ("foot", "Пешком"),
    "cycling": ("bike", "На велосипеде"),
}
ATTRIBUTION = "© OpenStreetMap contributors · маршрут OSRM/FOSSGIS · поиск Photon/komoot"


@dataclass
class RouteConfig:
    photon_url: str = "https://photon.komoot.io/api/"
    osrm_urls: dict = field(
        default_factory=lambda: {
            mode: f"https://routing.openstreetmap.de/routed-{profile}/route/v1/driving"
            for mode, (profile, _) in MODES.items()
        }
    )
    timeout_s: float = 12
    interval_s: float = 1.05
    metro_path: str | None = None
    user_agent: str = "FullDuplex-Route-Demo/1.0 (interactive user-requested routes)"

    def __post_init__(self):
        if set(self.osrm_urls) != set(MODES):
            raise ValueError("Configure separate OSRM endpoints for driving, walking and cycling")
        for url in [self.photon_url, *self.osrm_urls.values()]:
            parsed = urlsplit(url)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("Invalid routing provider endpoint")
        if not 0 < self.timeout_s <= 30 or not 1 <= self.interval_s <= 10:
            raise ValueError("Use timeout_s in (0,30] and interval_s in [1,10]")

    @classmethod
    def read(cls):
        path = os.environ.get("ROUTING_CONFIG")
        if not path:
            return cls()
        with open(path) as source:
            return cls(**json.load(source))


def coordinate(value):
    """Public input is latitude,longitude; GeoJSON/OSRM are longitude,latitude."""
    match = re.fullmatch(r"\s*([+-]?\d+(?:\.\d+)?)\s*[,;]\s*([+-]?\d+(?:\.\d+)?)\s*", value)
    if not match:
        return None
    lat, lon = map(float, match.groups())
    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise ValueError("Координаты вне диапазона: широта −90…90, долгота −180…180.")
    return {"name": f"{lat:g}, {lon:g}", "lat": lat, "lon": lon}


def valid_point(point):
    return (
        isinstance(point, (list, tuple))
        and len(point) == 2
        and all(type(x) in (int, float) and math.isfinite(x) for x in point)
        and -180 <= point[0] <= 180
        and -90 <= point[1] <= 90
    )


def distance_km(first, second):
    lat1, lat2 = math.radians(first["lat"]), math.radians(second["lat"])
    a = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(math.radians(second["lon"] - first["lon"]) / 2) ** 2
    )
    return 12742 * math.asin(min(1, math.sqrt(a)))


def instruction(step):
    maneuver = step.get("maneuver", {})
    kind, modifier = maneuver.get("type", ""), maneuver.get("modifier", "")
    directions = {
        "left": "налево",
        "right": "направо",
        "slight left": "плавно налево",
        "slight right": "плавно направо",
        "sharp left": "резко налево",
        "sharp right": "резко направо",
        "straight": "прямо",
        "uturn": "на разворот",
    }
    if kind == "depart":
        text = "Начните движение"
    elif kind == "arrive":
        text = "Прибытие в точку маршрута"
    elif kind in {"roundabout", "rotary"}:
        exit_number = maneuver.get("exit")
        text = (
            f"Круговое движение, съезд {exit_number}"
            if type(exit_number) is int
            else "Круговое движение"
        )
    elif kind in {"turn", "end of road", "fork", "off ramp", "on ramp"}:
        text = "Двигайтесь " + directions.get(modifier, "по маршруту")
    else:
        text = "Продолжайте " + directions.get(modifier, "движение")
    street = str(step.get("name", ""))[:160]
    if street:
        text += f" · {street}"
    metres = step.get("distance", 0)
    if type(metres) in (int, float) and math.isfinite(metres) and metres > 0:
        text += f" · {round(metres)} м"
    return text


class RateLimit:
    """Reserve request times across short-lived clients and event loops."""

    def __init__(self):
        self.lock = Lock()
        self.next_request = {}

    def reserve(self, host, interval):
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_request.get(host, 0))
            self.next_request[host] = start + interval
            return start - now


class RouteClient:
    def __init__(self, config=None, limit=None):
        self.config = config or RouteConfig.read()
        self.session = None
        self.limit = limit or RateLimit()
        self.metro = None

    def metro_network(self):
        if self.metro is None:
            from .metro import MetroNetwork

            self.metro = MetroNetwork(self.config.metro_path)
        return self.metro

    async def close(self):
        if self.session:
            await self.session.close()

    async def http(self, url, params, timings, stage):
        host = urlsplit(url).netloc
        delay = self.limit.reserve(host, self.config.interval_s)
        if delay:
            await asyncio.sleep(delay)
            timings["rate_limit_wait"] = timings.get("rate_limit_wait", 0) + delay * 1000
        if self.session is None:
            self.session = aiohttp.ClientSession(
                trust_env=True,
                headers={"User-Agent": self.config.user_agent},
                timeout=aiohttp.ClientTimeout(total=self.config.timeout_s),
            )
        start = time.perf_counter()
        try:
            async with self.session.get(url, params=params, allow_redirects=False) as response:
                if response.status != 200:
                    raise ValueError("Сервис маршрутов временно недоступен. Попробуйте позже.")
                body = bytearray()
                async for block in response.content.iter_chunked(65536):
                    body.extend(block)
                    if len(body) > 2_000_000:
                        raise ValueError(
                            "Маршрут слишком большой. Уточните более короткий участок."
                        )
                data = json.loads(body)
                if not isinstance(data, dict):
                    raise ValueError("Сервис вернул неподдерживаемый ответ.")
                return data
        finally:
            timings[stage] = timings.get(stage, 0) + (time.perf_counter() - start) * 1000

    async def geocode(self, query, city, timings):
        direct = coordinate(query)
        if direct:
            return [direct]
        q = query if not city or city.casefold() in query.casefold() else f"{query}, {city}"
        data = await self.http(
            self.config.photon_url, {"q": q, "limit": 5}, timings, "geocoding_http"
        )
        candidates = []
        for feature in data.get("features", [])[:5]:
            point = feature.get("geometry", {}).get("coordinates")
            properties = feature.get("properties", {})
            if not valid_point(point):
                continue
            parts = [
                properties.get("name"),
                " ".join(str(properties.get(k, "")) for k in ("street", "housenumber")).strip(),
                properties.get("city") or properties.get("town") or properties.get("village"),
                properties.get("country"),
            ]
            name = ", ".join(dict.fromkeys(str(x) for x in parts if x))[:300]
            item = {"name": name or query, "lon": point[0], "lat": point[1]}
            if all(distance_km(item, prev) > 0.4 for prev in candidates):
                candidates.append(item)
        return candidates

    async def route(self, origin, destination, mode="walking", city="", via=None):
        start = time.perf_counter()
        timings = {}
        if mode not in {*MODES, "metro"}:
            raise ValueError("Выберите один из доступных способов передвижения.")

        def text(value, limit):
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value) > limit
                or any(ord(c) < 32 for c in value)
            ):
                raise ValueError("Укажите адрес или координаты точки маршрута.")
            return " ".join(value.split())

        origin, destination = text(origin, 200), text(destination, 200)
        if not isinstance(city, str) or len(city) > 100:
            raise ValueError("Укажите название города длиной до ста символов.")
        via = [] if via is None else via
        if not isinstance(via, list) or len(via) > 2:
            raise ValueError("Допустимо не больше двух промежуточных точек.")
        queries = [origin, *[text(q, 200) for q in via], destination]
        try:
            async with asyncio.timeout(self.config.timeout_s):
                places = []
                for query in queries:
                    candidates = (
                        self.metro_network().find_places(query, city) if mode == "metro" else []
                    )
                    if not candidates:
                        candidates = await self.geocode(query, city, timings)
                    if not candidates:
                        return {
                            "status": "needs_clarification",
                            "query": query,
                            "message": "Точка не найдена. Уточните город, адрес или передайте координаты.",
                            "candidates": [],
                        }
                    # Do not silently choose between distant matches for an underspecified name.
                    if (
                        not city
                        and len(candidates) > 1
                        and distance_km(candidates[0], candidates[1]) > 20
                    ):
                        return {
                            "status": "needs_clarification",
                            "query": query,
                            "message": "Найдено несколько мест. Уточните город или полный адрес.",
                            "candidates": candidates[:3],
                        }
                    places.append(candidates[0])
                if mode == "metro":
                    result = await self.metro_network().route(self, places, queries, city, timings)
                else:
                    result = await self.street_route(places, mode, timings)
        except (
            asyncio.TimeoutError,
            aiohttp.ClientError,
            json.JSONDecodeError,
            UnicodeError,
        ) as exc:
            raise ValueError(
                "Сервис маршрутов не ответил вовремя или недоступен. Попробуйте ещё раз."
            ) from exc
        result["cached"] = False
        request = {"origin": origin, "destination": destination, "city": city, "via": via}
        result["_view"]["request"] = request
        timings["total"] = (time.perf_counter() - start) * 1000
        result["timings_ms"] = {k: round(v, 2) for k, v in timings.items()}
        return result

    async def street_route(self, places, mode, timings):
        coords = ";".join(f"{p['lon']:.6f},{p['lat']:.6f}" for p in places)
        data = await self.http(
            self.config.osrm_urls[mode].rstrip("/") + "/" + coords,
            {
                "geometries": "geojson",
                "overview": "simplified",
                "steps": "true",
                "alternatives": "false",
            },
            timings,
            "routing_http",
        )
        if data.get("code") != "Ok" or not data.get("routes"):
            raise ValueError("Между этими точками не найден маршрут выбранным способом.")
        route = data["routes"][0]
        geometry = route.get("geometry", {}).get("coordinates", [])
        if not 2 <= len(geometry) <= 5000 or not all(valid_point(p) for p in geometry):
            raise ValueError("Сервис вернул неподдерживаемую геометрию маршрута.")
        for number in (route.get("distance"), route.get("duration")):
            if type(number) not in (int, float) or not math.isfinite(number) or number < 0:
                raise ValueError("Сервис вернул некорректное расстояние или время.")
        # Far road snapping can turn an inaccessible address into a misleading route.
        waypoints = data.get("waypoints", [])
        if len(waypoints) != len(places) or any(
            type(w.get("distance")) not in (int, float)
            or not math.isfinite(w["distance"])
            or not 0 <= w["distance"] <= 1500
            for w in waypoints
        ):
            raise ValueError(
                "Точка слишком далеко от доступной дороги. Уточните вход или координаты."
            )
        steps = [instruction(s) for leg in route.get("legs", []) for s in leg.get("steps", [])]
        url = "https://www.openstreetmap.org/directions?" + urlencode(
            {
                "engine": f"fossgis_osrm_{MODES[mode][0]}",
                "route": f"{places[0]['lat']},{places[0]['lon']};{places[-1]['lat']},{places[-1]['lon']}",
            }
        )
        km, minutes = round(route["distance"] / 1000, 1), max(1, round(route["duration"] / 60))
        summary = f"{MODES[mode][1]}: примерно {minutes} мин, {km:g} км. Без учёта пробок и расписаний транспорта."
        result = {
            "status": "ok",
            "summary": summary,
            "origin": places[0],
            "destination": places[-1],
            "via": places[1:-1],
            "mode": mode,
            "distance_km": km,
            "duration_minutes": minutes,
            "cached": False,
            "_view": {
                "kind": "route",
                "from": places[0],
                "to": places[-1],
                "via": places[1:-1],
                "coordinates": geometry,
                "distance_m": route["distance"],
                "duration_s": route["duration"],
                "mode": mode,
                "steps": steps,
                "attribution": ATTRIBUTION,
                "map_url": url if len(places) == 2 else "",
            },
        }
        return result
