"""Cited encyclopedia lookup and exact mathematics."""

import ast
import json
import logging
import math
import os
from typing import Annotated, Any, Literal
from urllib.parse import quote

import aiohttp
import sympy as sp
from pydantic import Field

X = sp.Symbol("x", real=True)


def parse_expression(text, *, polynomial=False, denominators=None):
    """Construct SymPy objects from a small AST; never evaluate input as code."""
    if not isinstance(text, str) or not 1 <= len(text) <= 180:
        raise ValueError("Expression must contain 1..180 characters")
    try:
        node = ast.parse(text.strip().replace("^", "**"), mode="eval")
    except SyntaxError as exc:
        raise ValueError("Invalid expression") from exc
    if len(list(ast.walk(node))) > 64:
        raise ValueError("Expression is too complex")

    def convert(item, depth=0):
        if depth > 12:
            raise ValueError("Expression is too deeply nested")
        if isinstance(item, ast.Constant) and type(item.value) in (int, float):
            if not math.isfinite(item.value) or abs(item.value) > 10000:
                raise ValueError("Constant is out of range")
            return sp.Rational(str(item.value))
        if isinstance(item, ast.Name) and item.id in {"x", "pi", "e"}:
            return {"x": X, "pi": sp.pi, "e": sp.E}[item.id]
        if isinstance(item, ast.UnaryOp) and isinstance(item.op, (ast.USub, ast.UAdd)):
            value = convert(item.operand, depth + 1)
            return -value if isinstance(item.op, ast.USub) else value
        if isinstance(item, ast.BinOp):
            left, right = convert(item.left, depth + 1), convert(item.right, depth + 1)
            if isinstance(item.op, ast.Div) and right.has(X):
                if polynomial:
                    raise ValueError(
                        "Polynomial equations cannot have a variable in the denominator"
                    )
                if denominators is not None:
                    denominators.append(right)
            if isinstance(item.op, ast.Pow):
                if polynomial and left.has(X) and not (right.is_integer and right.is_nonnegative):
                    raise ValueError("Use nonnegative integer powers in polynomial equations")
                if not right.is_number or not right.is_real or abs(float(right)) > 6:
                    raise ValueError("Power must be a number between -6 and 6")
                if left.is_number and left.is_real and abs(float(left)) > 1e6:
                    raise ValueError("Power base is too large")
                if denominators is not None and right.is_negative and left.has(X):
                    denominators.append(left)
                return left**right
            operators = {
                ast.Add: lambda: left + right,
                ast.Sub: lambda: left - right,
                ast.Mult: lambda: left * right,
                ast.Div: lambda: left / right,
            }
            if type(item.op) in operators:
                return operators[type(item.op)]()
        if (
            isinstance(item, ast.Call)
            and isinstance(item.func, ast.Name)
            and item.func.id in {"sin", "cos", "sqrt", "exp", "log", "abs"}
            and len(item.args) == 1
            and not item.keywords
        ):
            functions = {
                "sin": sp.sin,
                "cos": sp.cos,
                "sqrt": sp.sqrt,
                "exp": sp.exp,
                "log": sp.log,
                "abs": sp.Abs,
            }
            argument = convert(item.args[0], depth + 1)
            if polynomial and argument.has(X):
                raise ValueError("Use plot for non-polynomial expressions")
            return functions[item.func.id](argument)
        raise ValueError("Use x, numbers, arithmetic, sin, cos, sqrt, exp, log or abs")

    try:
        value = convert(node.body)
    except OverflowError as exc:
        raise ValueError("Expression is out of range") from exc
    if value.has(sp.zoo, sp.oo, -sp.oo, sp.nan) or value.is_real is False:
        raise ValueError("Expression is not finite and real")
    return value


def solve_math(
    expression: str,
    operation: Annotated[
        Literal["solve", "plot"],
        Field(
            description="solve: решить уравнение И показать график; plot: только график без решения. Если нужны корни, всегда solve."
        ),
    ] = "solve",
    x_min: float = -5,
    x_max: float = 5,
) -> dict[str, Any]:
    """Точно решить полиномиальное уравнение до 4-й степени или построить график.
    solve возвращает одновременно корни, решение и график.
    expression: явные умножения и x, например x^2-5*x+6=0. Для графика sin(x)
    или другой функции выбирай operation=plot. Показывает решение и интерактивный
    график; диапазон x_min..x_max можно менять новым вызовом. Корни только вещественные.
    """
    if not all(math.isfinite(v) and abs(v) <= 100 for v in (x_min, x_max)) or x_max - x_min < 0.1:
        raise ValueError("Use a finite increasing interval within -100..100")
    if not isinstance(expression, str) or operation not in ("plot", "solve"):
        raise ValueError("Expected a text expression and solve or plot")
    parts = expression.split("=")
    if len(parts) > 2:
        raise ValueError("Use at most one equals sign")
    # Capture divisors before simplification removes holes such as x/x at zero.
    denominators = []
    sides = [
        parse_expression(part, polynomial=operation == "solve", denominators=denominators)
        for part in parts
    ]
    expr = sides[0] - (sides[1] if len(sides) == 2 else 0)
    roots, numeric_roots, steps = [], [], []
    if operation == "solve":
        if not expr.is_polynomial(X):
            raise ValueError("Exact solving supports polynomials; use plot for other functions")
        polynomial = sp.Poly(expr, X)
        if polynomial.degree() > 4 or any(abs(float(c)) > 100000 for c in polynomial.all_coeffs()):
            raise ValueError("Use a polynomial of degree at most four with small coefficients")
        solutions = sp.solveset(expr, X, domain=sp.S.Reals)
        if solutions == sp.S.Reals:
            result = "Подходит любое вещественное число"
        elif solutions == sp.S.EmptySet:
            result = "Вещественных корней нет"
        elif isinstance(solutions, sp.FiniteSet):
            ordered = sorted(solutions, key=float)
            roots = [str(value) for value in ordered]
            numeric_roots = [float(value) for value in ordered]
            result = "x = " + "; ".join(roots)
        else:
            raise ValueError("Could not obtain a finite exact solution")
        steps = [
            f"Приводим к нулю: {sp.expand(expr)} = 0",
            f"Разложение: {sp.factor(expr)} = 0",
            result,
        ]
    else:
        formula = expression if len(parts) == 1 else f"({parts[0]}) - ({parts[1]})"
        result = f"График f(x) = {formula} на [{x_min:g}; {x_max:g}]"
    points = []
    evaluate = sp.lambdify(X, expr, modules="math", cse=False)
    divisors = [sp.lambdify(X, d, modules="math") for d in denominators]
    previous = []
    for index in range(241):
        x = x_min + (x_max - x_min) * index / 240
        try:
            current = [float(d(x)) for d in divisors]
            if any(not v or not math.isfinite(v) for v in current):
                raise ValueError("Undefined point")
            if any((a < 0) != (b < 0) for a, b in zip(previous, current)):
                # A null sample breaks the line across a pole between grid points.
                points.append({"x": round((points[-1]["x"] + x) / 2, 7), "y": None})
            previous = current
            y = float(evaluate(x))
            y = round(y, 7) if math.isfinite(y) and abs(y) <= 1e6 else None
        except (ValueError, TypeError, OverflowError, ZeroDivisionError):
            previous = []
            y = None
        points.append({"x": round(x, 7), "y": y})
    return {
        "expression": expression,
        "operation": operation,
        "result": result,
        "roots": roots,
        "domain": "вещественные числа",
        "steps": steps,
        "_view": {
            "kind": "math",
            "title": "Решение и график" if operation == "solve" else "График функции",
            "expression": expression,
            "result": result,
            "steps": steps,
            "variable": "x",
            "domain": "вещественные числа",
            "plot": {"points": points, "x_label": "x", "y_label": "f(x)", "roots": numeric_roots},
        },
    }


def right_triangle(
    a: float | None = None,
    b: float | None = None,
    c: float | None = None,
    angle_a_degrees: float | None = None,
    unit: str = "",
) -> dict[str, Any]:
    """Вычислить стороны и углы прямоугольного треугольника и показать чертёж.
    Прямой угол C; катет a=BC напротив угла A; катет b=AC прилегает к A;
    гипотенуза c=AB. Укажи две стороны ИЛИ одну сторону и острый угол A в градусах.
    По рисунку сначала установи, какой катет противолежит указанному углу:
    его длина идёт в a, прилежащий в b. Не угадывай неразборчивые значения.
    Дополнительные заданные числа проверяются на согласованность. unit, например см.
    """
    given = {key: value for key, value in {"a": a, "b": b, "c": c}.items() if value is not None}
    if any(
        type(v) not in (float, int) or not math.isfinite(v) or not 0 < v <= 1e6
        for v in given.values()
    ):
        raise ValueError("Длины должны быть положительными и не больше миллиона")
    if not isinstance(unit, str) or len(unit) > 20:
        raise ValueError("Используйте короткую единицу длины")
    if angle_a_degrees is not None and (
        type(angle_a_degrees) not in (int, float)
        or not math.isfinite(angle_a_degrees)
        or not 0 < angle_a_degrees < 90
    ):
        raise ValueError("Острый угол A должен быть между нулём и 90 градусами")
    if len(given) < 2 and (not given or angle_a_degrees is None):
        raise ValueError("Нужны две стороны или одна сторона и острый угол")
    values = {k: sp.Rational(str(v)) for k, v in given.items()}
    steps = []
    if "a" in values and "b" in values:
        av, bv = values["a"], values["b"]
        cv = sp.sqrt(av**2 + bv**2)
        steps.append("Теорема Пифагора: c² = a² + b²")
    elif "c" in values and ("a" in values or "b" in values):
        cv = values["c"]
        known = values.get("a", values.get("b"))
        if known >= cv:
            raise ValueError("Гипотенуза должна быть длиннее каждого катета")
        missing = sp.sqrt(cv**2 - known**2)
        av, bv = (known, missing) if "a" in values else (missing, known)
        steps.append("Теорема Пифагора: неизвестный катет = √(c² − известный катет²)")
    else:
        angle = sp.Rational(str(angle_a_degrees)) * sp.pi / 180
        if "c" in values:
            cv = values["c"]
            av, bv = cv * sp.sin(angle), cv * sp.cos(angle)
            steps.append("a = c · sin(A); b = c · cos(A)")
        elif "a" in values:
            av = values["a"]
            cv, bv = av / sp.sin(angle), av / sp.tan(angle)
            steps.append("b = a / tan(A); c = a / sin(A)")
        else:
            bv = values["b"]
            av, cv = bv * sp.tan(angle), bv / sp.cos(angle)
            steps.append("a = b · tan(A); c = b / cos(A)")
    calculated = {"a": av, "b": bv, "c": cv}
    numbers = {k: float(v) for k, v in calculated.items()}
    for key, value in given.items():
        if not math.isclose(value, numbers[key], rel_tol=1e-5, abs_tol=1e-7):
            raise ValueError("Заданные стороны противоречат теореме Пифагора")
    angle_a = math.degrees(math.atan2(numbers["a"], numbers["b"]))
    if angle_a_degrees is not None and not math.isclose(angle_a, angle_a_degrees, abs_tol=1e-4):
        raise ValueError("Указанный угол не согласуется с длинами сторон")
    suffix = f" {unit}" if unit else ""

    def label(key):
        exact = str(sp.simplify(calculated[key]))
        numeric = f"{numbers[key]:.6g}"
        return f"{key} = {exact}" + (f" ≈ {numeric}" if exact != numeric else "") + suffix

    labels = {k: label(k) for k in calculated}
    result = "; ".join(labels.values()) + f"; A = {angle_a:.6g}°; B = {90 - angle_a:.6g}°"
    steps.extend([labels["a"], labels["b"], labels["c"], f"A + B = 90°; B = {90 - angle_a:.6g}°"])
    # Normalised coordinates avoid huge SVG coordinates. Short sides stay visible;
    # all exact values are labelled and the drawing explicitly says schematic.
    scale = max(numbers["a"], numbers["b"])
    width, height = max(0.18, numbers["b"] / scale), max(0.18, numbers["a"] / scale)
    givens = [f"{k} = {v:g}{suffix}" for k, v in given.items()]
    if angle_a_degrees is not None:
        givens.append(f"A = {angle_a_degrees:g}°")
    return {
        "result": result,
        "sides": numbers,
        "exact_sides": {k: str(sp.simplify(v)) for k, v in calculated.items()},
        "angles_degrees": {"A": angle_a, "B": 90 - angle_a, "C": 90},
        "unit": unit,
        "givens": givens,
        "steps": steps,
        "_view": {
            "kind": "geometry",
            "title": "Прямоугольный треугольник · схема",
            "result": result,
            "steps": steps,
            "givens": givens,
            "vertices": [
                {"name": "C", "x": 0, "y": 0},
                {"name": "A", "x": width, "y": 0},
                {"name": "B", "x": 0, "y": height},
            ],
            "edges": [
                {"from": "B", "to": "C", "label": labels["a"]},
                {"from": "C", "to": "A", "label": labels["b"]},
                {"from": "A", "to": "B", "label": labels["c"]},
            ],
            "right_angle": "C",
            "angles": [
                {"vertex": "A", "label": f"{angle_a:.4g}°"},
                {"vertex": "B", "label": f"{90 - angle_a:.4g}°"},
            ],
        },
    }


async def wiki_lookup(query: str) -> dict[str, Any]:
    """Найти до трёх статей в русской Википедии, краткие сведения и ссылки на источники.
    Для просьбы найти, проверить в Википедии или показать источники. Это энциклопедия,
    не поиск свежих новостей во всём интернете. query — короткая тема по-русски.
    """
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 160:
        raise ValueError("Use a short search topic")
    url = "https://ru.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "formatversion": 2,
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": 3,
        "gsrnamespace": 0,
        "prop": "extracts|info|revisions",
        "exintro": 1,
        "explaintext": 1,
        "exchars": 1200,
        "inprop": "url",
        "rvprop": "ids|timestamp",
    }
    contact = os.getenv("WIKIMEDIA_CONTACT", "").strip()
    agent = f"FullDuplex/0.1 ({contact or 'interactive encyclopedia lookup'}) aiohttp/{aiohttp.__version__}"
    async with aiohttp.ClientSession(
        trust_env=True, headers={"User-Agent": agent}, timeout=aiohttp.ClientTimeout(total=6)
    ) as client:
        async with client.get(url, params=params, allow_redirects=False) as response:
            if response.status == 403 and not contact:
                logging.getLogger(__name__).warning(
                    "Wikipedia returned HTTP 403. Set WIKIMEDIA_CONTACT to a public project URL "
                    "or operator email before starting the server."
                )
            if response.status != 200:
                raise ValueError("Wikipedia search is temporarily unavailable")
            body = bytearray()
            async for chunk in response.content.iter_chunked(65536):
                body.extend(chunk)
                if len(body) > 1024 * 1024:
                    raise ValueError("Wikipedia response too large")
            payload = json.loads(body)
    if "error" in payload:
        raise ValueError("Wikipedia search is temporarily unavailable")
    items = []
    for page in sorted(
        payload.get("query", {}).get("pages", []), key=lambda item: item.get("index", 0)
    ):
        revision = (page.get("revisions") or [{}])[0]
        items.append(
            {
                "title": page["title"],
                "url": page.get("fullurl", "https://ru.wikipedia.org/wiki/" + quote(page["title"])),
                "snippet": page.get("extract", "")[:1200],
                "revision_id": revision.get("revid"),
                "revision_timestamp": revision.get("timestamp"),
                "revision_url": f"https://ru.wikipedia.org/w/index.php?oldid={revision['revid']}"
                if revision.get("revid")
                else None,
            }
        )
    return {
        "query": query,
        "items": items,
        "source": "Русская Википедия",
        "_view": {"kind": "sources", "title": query, "items": items},
    }
