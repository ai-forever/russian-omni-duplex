"""Moscow metro planning on an attributed static network, never cached routes.

The network is reference data loaded once. Every request runs a fresh shortest
path search; access/egress street routes are requested afresh from OSRM.
"""

import heapq
import json
import math
import re
import time
from pathlib import Path

from .routes import distance_km, valid_point


def normalize(text):
    text = text.casefold().replace("ё", "е")
    text = re.sub(
        r"\b(станция|станции|станцию|метро|москва|московская|москве|г|ст|м)\b\.?", " ", text
    )
    return re.sub(r"[^а-яa-z0-9]+", "", text)


class MetroNetwork:
    def __init__(self, path=None):
        path = Path(path) if path else Path(__file__).parent / "data/moscow_metro.json"
        if not path.is_file():
            raise ValueError(
                "Данные метро пока недоступны. Пеший маршрут вместо метро не рассчитывался."
            )
        data = json.loads(path.read_text())
        self.metadata = data["metadata"]
        self.stations = data["stations"]
        self.edges = {key: [] for key in self.stations}
        for key, station in self.stations.items():
            if not valid_point([station["lon"], station["lat"]]):
                raise ValueError("Некорректные координаты станции метро.")
            station["id"] = key
        for edge in data["edges"]:
            a, b, duration = edge["from"], edge["to"], edge["duration_s"]
            if (
                a not in self.stations
                or b not in self.stations
                or type(duration) not in (int, float)
                or not math.isfinite(duration)
                or duration <= 0
            ):
                raise ValueError("Некорректный участок сети метро.")
            if edge["kind"] not in ("metro", "transfer"):
                raise ValueError("Некорректный тип участка метро.")
            self.edges[a].append((b, edge))
            if edge.get("bidirectional", True):
                self.edges[b].append(
                    (
                        a,
                        {
                            **edge,
                            "from": b,
                            "to": a,
                            **(
                                {"coordinates": list(reversed(edge["coordinates"]))}
                                if "coordinates" in edge
                                else {}
                            ),
                        },
                    )
                )

    def check_city(self, city):
        if city and normalize(city) not in ("", "moscow"):
            # normalize('Москва') is empty; unrelated city names must not use Moscow's graph.
            raise ValueError(
                "Расчёт метро доступен только для Москвы. Для этого города сеть метро не подключена."
            )

    def find_places(self, query, city):
        self.check_city(city)
        key = normalize(query)
        if not key:
            return []
        matches = [s for s in self.stations.values() if normalize(s["name"]) == key]
        result = []
        for s in matches:
            item = {"name": f"Станция метро {s['name']}, Москва", "lat": s["lat"], "lon": s["lon"]}
            if all(distance_km(item, prev) > 0.4 for prev in result):
                result.append(item)
        return result[:3]

    def candidates(self, place, query):
        key = normalize(query)
        exact = [s for s in self.stations.values() if normalize(s["name"]) == key]
        if exact:
            return [(s["id"], 0.0, True) for s in exact]
        nearby = sorted((distance_km(place, s), s["id"]) for s in self.stations.values())
        if not nearby or nearby[0][0] > 3:
            raise ValueError(
                "Точка далеко от подключённой сети метро Москвы. Уточните адрес или станцию."
            )
        return [(key, km * 1000 / 1.3, False) for km, key in nearby[:3] if km <= 3]

    def shortest(self, starts, ends):
        goals = {key: duration for key, duration, _ in ends}
        distances, previous, start_for, heap = {}, {}, {}, []
        for key, duration, _ in starts:
            if duration < distances.get(key, math.inf):
                distances[key], start_for[key] = duration, key
                heapq.heappush(heap, (duration, key))
        best = None
        while heap:
            distance, key = heapq.heappop(heap)
            if distance != distances[key]:
                continue
            if best and distance > best[0]:
                break
            if key in goals:
                candidate = (distance + goals[key], key)
                if best is None or candidate < best:
                    best = candidate
            for target, edge in self.edges[key]:
                proposal = distance + edge["duration_s"]
                if proposal < distances.get(target, math.inf):
                    distances[target], previous[target], start_for[target] = (
                        proposal,
                        (key, edge),
                        start_for[key],
                    )
                    heapq.heappush(heap, (proposal, target))
        if best is None:
            raise ValueError("Между станциями не найден путь в подключённой сети метро.")
        key = best[1]
        path, nodes = [], [key]
        while key in previous:
            key, edge = previous[key]
            path.append(edge)
            nodes.append(key)
        return list(reversed(nodes)), list(reversed(path))

    def segment(self, nodes, edges):
        result = []
        for i, edge in enumerate(edges):
            first, last = self.stations[nodes[i]], self.stations[nodes[i + 1]]
            kind = edge["kind"]
            line = first.get("line_name", first.get("line", "")) if kind == "metro" else ""
            coords = edge.get(
                "coordinates", [[first["lon"], first["lat"]], [last["lon"], last["lat"]]]
            )
            if len(coords) < 2 or not all(valid_point(p) for p in coords):
                raise ValueError("Некорректная геометрия участка метро.")
            length = sum(
                distance_km({"lon": a[0], "lat": a[1]}, {"lon": b[0], "lat": b[1]}) * 1000
                for a, b in zip(coords, coords[1:])
            )
            if (
                result
                and kind == "metro"
                and result[-1]["kind"] == "metro"
                and result[-1].get("line") == line
            ):
                seg = result[-1]
                seg["to"] = last["name"]
                seg["duration_s"] += edge["duration_s"]
                seg["distance_m"] += length
                seg["coordinates"].extend(coords[1:])
                seg["stops"].append(last["name"])
            else:
                result.append(
                    {
                        "kind": kind,
                        "from": first["name"],
                        "to": last["name"],
                        "duration_s": edge["duration_s"],
                        "distance_m": length,
                        "coordinates": list(coords),
                        "line": line,
                        "color": first.get("color", "#437bce") if kind == "metro" else "#777777",
                        "stops": [first["name"], last["name"]],
                    }
                )
        return result

    async def route(self, client, places, queries, city, timings):
        self.check_city(city)
        if any(not 54.9 <= p["lat"] <= 56.2 or not 36.8 <= p["lon"] <= 38.1 for p in places):
            raise ValueError("Расчёт метро доступен только для подключённой сети Москвы.")
        started = time.perf_counter()
        segments, all_nodes = [], []
        search_ms = 0.0
        for origin, destination, oq, dq in zip(places, places[1:], queries, queries[1:]):
            starts, ends = self.candidates(origin, oq), self.candidates(destination, dq)
            search_started = time.perf_counter()
            nodes, edges = self.shortest(starts, ends)
            search_ms += (time.perf_counter() - search_started) * 1000
            if not edges:
                raise ValueError(
                    "Это одна станция метро. Укажите другую конечную станцию или выберите пешком."
                )
            begin, end = self.stations[nodes[0]], self.stations[nodes[-1]]
            for place, station, exact, before in (
                (origin, begin, dict((k, e) for k, _, e in starts)[nodes[0]], True),
                (destination, end, dict((k, e) for k, _, e in ends)[nodes[-1]], False),
            ):
                if exact:
                    continue
                # Network station points approximate access locations. OSRM checks
                # the actual pedestrian path; do not use straight-line walk ETA.
                pairs = [place, station] if before else [station, place]
                walk = (await client.street_route(pairs, "walking", timings))["_view"]
                if walk["distance_m"] > 6000:
                    raise ValueError(
                        "Пеший подход к метро слишком длинный. Уточните станцию или вход."
                    )
                seg = {
                    "kind": "walking",
                    "from": pairs[0]["name"],
                    "to": pairs[1]["name"],
                    "duration_s": walk["duration_s"],
                    "distance_m": walk["distance_m"],
                    "coordinates": walk["coordinates"],
                }
                if before:
                    segments.append(seg)
                else:
                    end_walk = seg
            segments.extend(self.segment(nodes, edges))
            if not dict((k, e) for k, _, e in ends)[nodes[-1]]:
                segments.append(end_walk)
            all_nodes.extend(nodes)
        if not any(s["kind"] == "metro" for s in segments):
            raise ValueError("Для этого маршрута нет поездки на метро. Выберите пешком.")
        coords = [point for segment in segments for point in segment["coordinates"]]
        if (
            len(segments) > 60
            or len(coords) > 5000
            or sum(len(s.get("stops", [])) for s in segments) > 100
        ):
            raise ValueError("Слишком длинный маршрут метро. Уточните участок.")
        duration = sum(s["duration_s"] for s in segments)
        distance = sum(s["distance_m"] for s in segments)
        transfers = sum(s["kind"] == "transfer" for s in segments)
        steps = []
        for seg in segments:
            label = (
                "Пешком"
                if seg["kind"] == "walking"
                else "Переход"
                if seg["kind"] == "transfer"
                else seg["line"]
            )
            steps.append(
                f"{label}: {seg['from']} → {seg['to']} · {max(1, round(seg['duration_s'] / 60))} мин"
            )
        minutes = max(1, round(duration / 60))
        note = self.metadata["duration_note"]
        timings["metro_search"] = search_ms
        timings["metro_total_including_walks"] = (time.perf_counter() - started) * 1000
        return {
            "status": "ok",
            "summary": f"На метро: примерно {minutes} мин; пересадок: {transfers}. {note}",
            "origin": places[0],
            "destination": places[-1],
            "via": places[1:-1],
            "mode": "metro",
            "distance_km": round(distance / 1000, 1),
            "duration_minutes": minutes,
            "transfers": transfers,
            "duration_note": note,
            "network_source": self.metadata,
            "_view": {
                "kind": "route",
                "from": places[0],
                "to": places[-1],
                "via": places[1:-1],
                "coordinates": coords,
                "distance_m": distance,
                "duration_s": duration,
                "mode": "metro",
                "steps": steps,
                "segments": segments,
                "transfers": transfers,
                "duration_note": note,
                "attribution": self.metadata["attribution"],
                "map_url": "",
            },
        }
