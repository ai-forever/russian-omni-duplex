"""Bounded public data lookups for the local voice assistant."""

import asyncio
import json
import math
import re
import time
from collections import OrderedDict
from copy import deepcopy
from datetime import datetime, timezone
from threading import Lock
from typing import Any
from urllib.parse import urlencode

import aiohttp


class ToolError(Exception):
    """A safe Russian message that may be shown to the user."""

    def __init__(self, message: str, code: str = "invalid_arguments"):
        super().__init__(message)
        self.code = code


_GEOCODING = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST = "https://api.open-meteo.com/v1/forecast"
_MAX_RESPONSE_BYTES = 1024 * 1024
_CONDITIONS = {
    0: "Ясно",
    1: "Преимущественно ясно",
    2: "Переменная облачность",
    3: "Пасмурно",
    45: "Туман",
    48: "Туман с изморозью",
    51: "Слабая морось",
    53: "Морось",
    55: "Сильная морось",
    56: "Слабая переохлаждённая морось",
    57: "Сильная переохлаждённая морось",
    61: "Небольшой дождь",
    63: "Дождь",
    65: "Сильный дождь",
    66: "Слабый ледяной дождь",
    67: "Сильный ледяной дождь",
    71: "Небольшой снег",
    73: "Снег",
    75: "Сильный снег",
    77: "Снежные зёрна",
    80: "Небольшой ливень",
    81: "Ливень",
    82: "Сильный ливень",
    85: "Небольшой снежный ливень",
    86: "Сильный снежный ливень",
    95: "Гроза",
    96: "Гроза с небольшим градом",
    99: "Гроза с сильным градом",
}


def _text(value: Any, limit: int = 200) -> str:
    return value.strip()[:limit] if isinstance(value, str) else ""


def _number(value: Any) -> float | int | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value):
            return value
    return None


def _condition(value: Any) -> tuple[int | None, str]:
    number = _number(value)
    code = int(number) if number is not None and number == int(number) else None
    return code, _CONDITIONS.get(code, "Нет данных")


class ResultCache:
    def __init__(self):
        self.lock = Lock()
        self.items = OrderedDict()

    def get(self, key):
        with self.lock:
            if key in self.items:
                expires, value = self.items[key]
                if time.monotonic() < expires:
                    self.items.move_to_end(key)
                    return {**deepcopy(value), "cached": True}
                del self.items[key]

    def put(self, key, result, ttl):
        with self.lock:
            self.items[key] = (time.monotonic() + ttl, deepcopy(result))
            self.items.move_to_end(key)
            if len(self.items) > 128:
                self.items.popitem(last=False)


class PublicTools:
    """Reuse one HTTP pool; execute accepts parsed arguments, never a URL.

    Successful results are copied into a bounded TTL cache. A cached result
    retains its original fetched_at; observed_at is the provider's local time,
    interpreted in the returned timezone. No model or GPU imports are needed.
    """

    definitions = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": (
                    "Обязательно вызывай перед каждым ответом о текущей погоде или прогнозе "
                    "на ближайшие три дня, включая вопросы о температуре, осадках и ветре. "
                    "Бери город из вопроса или предыдущих реплик пользователя. "
                    "Если город не указан, сначала спроси, в каком городе. "
                    "Не угадывай город и не сообщай погоду без результата инструмента."
                ),
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "city": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 100,
                            "description": "Название города, например Казань.",
                        },
                        "country_code": {
                            "type": "string",
                            "pattern": "^[A-Za-z]{2}$",
                            "description": "Код страны ISO 3166-1 alpha-2, если известен.",
                        },
                    },
                    "required": ["city"],
                },
            },
        },
    ]

    def __init__(
        self, session: aiohttp.ClientSession | None = None, *, timeout: float = 6.0, cache=None
    ):
        if not 0 < timeout <= 6:
            raise ValueError("timeout must be between 0 and 6 seconds")
        self.timeout = timeout
        self._session = session
        self._owns_session = session is None
        self._closed = False
        self._cache = cache or ResultCache()

    @staticmethod
    def label(name):
        return {"get_weather": "Проверяю погоду"}[name]

    @staticmethod
    def validate_arguments(name: str, arguments: dict) -> dict:
        if name != "get_weather":
            raise ToolError("Этот инструмент недоступен.", "unknown_tool")
        if not isinstance(arguments, dict) or set(arguments) - {"city", "country_code"}:
            raise ToolError("Некорректные параметры инструмента.")

        arguments = {key: value for key, value in arguments.items() if value is not None}

        city = arguments.get("city")
        if not isinstance(city, str) or not 1 <= len(city) <= 100:
            raise ToolError("Укажите название города длиной от одного до 100 символов.")
        city = " ".join(city.split()).casefold()
        if not city or any(ord(char) < 32 for char in city):
            raise ToolError("Укажите название города.")
        result = {"city": city}
        if "country_code" in arguments:
            code = arguments["country_code"]
            if not isinstance(code, str) or not re.fullmatch("[A-Za-z]{2}", code):
                raise ToolError("Код страны должен состоять из двух латинских букв.")
            result["country_code"] = code.upper()
        return result

    async def execute(self, name: str, arguments: dict) -> dict:
        arguments = self.validate_arguments(name, arguments)
        if self._closed:
            raise ToolError("Инструменты сейчас недоступны.", "unavailable")
        key = json.dumps([name, arguments], sort_keys=True, ensure_ascii=False)
        if cached := self._cache.get(key):
            return cached
        try:
            result = await asyncio.wait_for(self._weather(**arguments), self.timeout)
        except asyncio.TimeoutError as exc:
            raise ToolError("Сервис не ответил вовремя. Попробуйте ещё раз.", "timeout") from exc
        except aiohttp.ClientError as exc:
            raise ToolError(
                "Не удалось связаться с сервисом. Попробуйте позже.", "unavailable"
            ) from exc
        result.update(fetched_at=datetime.now(timezone.utc).isoformat(), cached=False)
        self._cache.put(key, result, 600.0)
        return result

    async def _http_json(self, url: str, params: dict) -> dict:
        if url not in (_GEOCODING, _FORECAST):
            raise ToolError("Этот источник данных недоступен.", "unknown_source")
        if self._session is None:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout),
                connector=aiohttp.TCPConnector(limit=4, limit_per_host=2),
                headers={"User-Agent": "FullDuplex/1.0"},
                trust_env=True,
            )
        async with self._session.get(url, params=params, allow_redirects=False) as response:
            if response.status != 200:
                raise ToolError("Источник данных временно недоступен.", "unavailable")
            data = bytearray()
            async for chunk in response.content.iter_chunked(65536):
                data.extend(chunk)
                if len(data) > _MAX_RESPONSE_BYTES:
                    raise ToolError("Источник вернул слишком большой ответ.", "invalid_response")
            try:
                payload = json.loads(data)
            except (ValueError, UnicodeError) as exc:
                raise ToolError("Источник вернул некорректные данные.", "invalid_response") from exc
            if not isinstance(payload, dict) or payload.get("error"):
                raise ToolError("Источник вернул некорректные данные.", "invalid_response")
            return payload

    async def _weather(self, city: str, country_code: str | None = None) -> dict:
        params = {"name": city, "count": 5, "language": "ru", "format": "json"}
        if country_code:
            params["countryCode"] = country_code
        locations = (await self._http_json(_GEOCODING, params)).get("results")
        if locations is not None and not isinstance(locations, list):
            raise ToolError("Источник вернул некорректные данные о городе.", "invalid_response")
        candidates = []
        for row in (locations or [])[:5]:
            if not isinstance(row, dict) or not _text(row.get("name")):
                continue
            lat, lon = _number(row.get("latitude")), _number(row.get("longitude"))
            if lat is None or lon is None or not -90 <= lat <= 90 or not -180 <= lon <= 180:
                continue
            if country_code and _text(row.get("country_code")).upper() != country_code:
                continue
            candidates.append(row)
        if not candidates:
            raise ToolError("Не удалось найти город. Уточните название и страну.", "not_found")
        places = [r for r in candidates if _text(r.get("feature_code")).startswith("PPL")]
        location = max(places or candidates, key=lambda r: _number(r.get("population")) or 0)
        params = {
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
            "timezone": "auto",
            "forecast_days": 3,
            "temperature_unit": "celsius",
            "wind_speed_unit": "kmh",
        }
        forecast = await self._http_json(_FORECAST, params)
        current = forecast.get("current")
        if not isinstance(current, dict) or _number(current.get("temperature_2m")) is None:
            raise ToolError("Источник не вернул текущую погоду.", "no_data")
        code, condition = _condition(current.get("weather_code"))
        daily = forecast.get("daily")
        daily = daily if isinstance(daily, dict) else {}
        dates = daily.get("time")
        days = []
        for i, date in enumerate(dates[:3] if isinstance(dates, list) else []):
            if not isinstance(date, str):
                continue

            def number_at(key):
                values = daily.get(key)
                return _number(values[i]) if isinstance(values, list) and i < len(values) else None

            day_code, day_condition = _condition(number_at("weather_code"))
            days.append(
                {
                    "date": date[:10],
                    "min_c": number_at("temperature_2m_min"),
                    "max_c": number_at("temperature_2m_max"),
                    "rain_percent": number_at("precipitation_probability_max"),
                    "weather_code": day_code,
                    "condition": day_condition,
                }
            )
        return {
            "kind": "weather",
            "city": _text(location.get("name")),
            "country": _text(location.get("country")) or _text(location.get("country_code")),
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "timezone": _text(forecast.get("timezone")) or _text(location.get("timezone")) or None,
            "observed_at": _text(current.get("time"), 64) or None,
            "current": {
                "temperature_c": _number(current.get("temperature_2m")),
                "feels_like_c": _number(current.get("apparent_temperature")),
                "wind_kmh": _number(current.get("wind_speed_10m")),
                "condition": condition,
                "weather_code": code,
            },
            "daily": days,
            "source": {"name": "Open-Meteo", "url": _FORECAST + "?" + urlencode(params)},
        }

    async def close(self) -> None:
        self._closed = True
        if self._owns_session and self._session is not None:
            await self._session.close()
