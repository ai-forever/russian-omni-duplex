"""Russian cardinal numbers, dates and percentages for speech synthesis."""

import re

_ONES = [
    "",
    "один",
    "два",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
    "десять",
    "одиннадцать",
    "двенадцать",
    "тринадцать",
    "четырнадцать",
    "пятнадцать",
    "шестнадцать",
    "семнадцать",
    "восемнадцать",
    "девятнадцать",
]
_ONES_F = {1: "одна", 2: "две"}
_ONES_G = [
    "",
    "одного",
    "двух",
    "трёх",
    "четырёх",
    "пяти",
    "шести",
    "семи",
    "восьми",
    "девяти",
    "десяти",
    "одиннадцати",
    "двенадцати",
    "тринадцати",
    "четырнадцати",
    "пятнадцати",
    "шестнадцати",
    "семнадцати",
    "восемнадцати",
    "девятнадцати",
]
_ONES_GF = {1: "одной"}
_TENS = [
    "",
    "",
    "двадцать",
    "тридцать",
    "сорок",
    "пятьдесят",
    "шестьдесят",
    "семьдесят",
    "восемьдесят",
    "девяносто",
]
_TENS_G = [
    "",
    "",
    "двадцати",
    "тридцати",
    "сорока",
    "пятидесяти",
    "шестидесяти",
    "семидесяти",
    "восьмидесяти",
    "девяноста",
]
_HUNDREDS = [
    "",
    "сто",
    "двести",
    "триста",
    "четыреста",
    "пятьсот",
    "шестьсот",
    "семьсот",
    "восемьсот",
    "девятьсот",
]
_HUNDREDS_G = [
    "",
    "ста",
    "двухсот",
    "трёхсот",
    "четырёхсот",
    "пятисот",
    "шестисот",
    "семисот",
    "восьмисот",
    "девятисот",
]
_GEN_AFTER = {
    "около",
    "от",
    "до",
    "более",
    "больше",
    "меньше",
    "менее",
    "свыше",
    "порядка",
    "после",
    "из",
    "выше",
    "ниже",
    "вместо",
    "против",
    "без",
}
_SCALES = [
    (10**15, ("квадриллион", "квадриллиона", "квадриллионов"), False),
    (10**12, ("триллион", "триллиона", "триллионов"), False),
    (10**9, ("миллиард", "миллиарда", "миллиардов"), False),
    (10**6, ("миллион", "миллиона", "миллионов"), False),
    (1000, ("тысяча", "тысячи", "тысяч"), True),
]
_ORD_GEN = {
    1: "первого",
    2: "второго",
    3: "третьего",
    4: "четвёртого",
    5: "пятого",
    6: "шестого",
    7: "седьмого",
    8: "восьмого",
    9: "девятого",
    10: "десятого",
    11: "одиннадцатого",
    12: "двенадцатого",
    13: "тринадцатого",
    14: "четырнадцатого",
    15: "пятнадцатого",
    16: "шестнадцатого",
    17: "семнадцатого",
    18: "восемнадцатого",
    19: "девятнадцатого",
    20: "двадцатого",
    21: "двадцать первого",
    22: "двадцать второго",
    23: "двадцать третьего",
    24: "двадцать четвёртого",
    25: "двадцать пятого",
    26: "двадцать шестого",
    27: "двадцать седьмого",
    28: "двадцать восьмого",
    29: "двадцать девятого",
    30: "тридцатого",
    31: "тридцать первого",
}
MONTHS_GEN = (
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)
_FEM = (
    "тысяч",
    "покупк",
    "операци",
    "поездк",
    "категори",
    "копе",
    "минут",
    "секунд",
    "недел",
    "сумм",
    "трат",
)


def plural(n, forms):
    n = abs(n) % 100
    if 11 <= n <= 19:
        return forms[2]
    n %= 10
    return forms[0] if n == 1 else forms[1] if 2 <= n <= 4 else forms[2]


def _below_1000(n, feminine, genitive=False):
    out = []
    if n >= 100:
        out.append((_HUNDREDS_G if genitive else _HUNDREDS)[n // 100])
        n %= 100
    if n >= 20:
        out.append((_TENS_G if genitive else _TENS)[n // 10])
        n %= 10
    if n:
        if genitive:
            out.append(_ONES_GF[n] if feminine and n in _ONES_GF else _ONES_G[n])
        else:
            out.append(_ONES_F[n] if feminine and n in _ONES_F else _ONES[n])
    return out


def cardinal(n, feminine=False, genitive=False):
    """n in words; genitive after «около», «больше», «от» ... («около девяти тысяч», «больше двух миллионов»)."""
    if n == 0:
        return "нуля" if genitive else "ноль"
    out = ["минус"] if n < 0 else []
    n = abs(n)
    if n >= _SCALES[0][0] * 1000:
        return " ".join(out + [_ONES[int(d)] if d != "0" else "ноль" for d in str(n)])
    for base, forms, fem in _SCALES:
        if n >= base:
            k = n // base
            n %= base
            scale = (
                (forms[1] if k % 10 == 1 and k % 100 != 11 else forms[2])
                if genitive
                else plural(k, forms)
            )
            out += _below_1000(k, fem, genitive) + [scale]
    out += _below_1000(n, feminine, genitive)
    return " ".join(out)


_FRACTIONS = ("десят", "сот", "тысячн", "десятитысячн", "стотысячн", "миллионн")


def _decimal(n, digits):
    if len(digits) > len(_FRACTIONS):
        return cardinal(n) + " запятая " + " ".join(cardinal(int(d)) for d in digits)
    fraction = int(digits)
    whole = plural(n, ("целая", "целых", "целых"))
    unit = _FRACTIONS[len(digits) - 1] + plural(fraction, ("ая", "ых", "ых"))
    return f"{cardinal(n, feminine=True)} {whole} {cardinal(fraction, feminine=True)} {unit}"


_INTEGER = r"(?<!\w)(\d{1,3}(?:[  ]\d{3})+|\d+)"
_NUM = re.compile(_INTEGER + r"(?:[.,](\d+))?\s*(%|процент\w*)?(?=\W|$)")
_DEC_SCALE = re.compile(_INTEGER + r"[.,](\d+)\s*(миллион[а-я]*|тысяч[а-я]*)")


def _expand_scale(match):
    whole, fraction, scale = match.groups()
    places = 6 if scale.startswith("миллион") else 3
    # Shift the decimal point without rounding or converting through a float.
    integer = "".join(whole.split()) + fraction[:places].ljust(places, "0")
    tail = fraction[places:].rstrip("0")
    return (integer.lstrip("0") or "0") + ("," + tail if tail else "")


def verbalize(text):
    # «1,4 миллиона» / «2,5 тысячи» -> 1400000 / 2500 first, so they come out as «один миллион четыреста тысяч»
    text = _DEC_SCALE.sub(_expand_scale, text)

    def rep(m):
        raw, frac, pct = m.group(1), m.group(2), m.group(3)
        n = int(re.sub(r"[  ]", "", raw))
        after = text[m.end() : m.end() + 24].lstrip().lower()
        nxt = re.match(r"[а-яё]+", after)
        nxt = nxt.group(0) if nxt else ""
        before = re.findall(r"[а-яё]+", text[max(0, m.start() - 12) : m.start()].lower())
        gen = bool(before) and before[-1] in _GEN_AFTER
        if frac:
            if pct and frac == "5":
                return f"{cardinal(n)} с половиной процента"
            return _decimal(n, frac) + (" процента" if pct else "")
        if pct:
            forms = (
                ("процента", "процентов", "процентов")
                if gen
                else ("процент", "процента", "процентов")
            )
            return f"{cardinal(n, genitive=gen)} {plural(n, forms)}"
        if nxt in MONTHS_GEN and 1 <= n <= 31:  # a date: «семнадцатого сентября»
            return _ORD_GEN[n]
        fem = nxt.startswith(_FEM)
        words = cardinal(n, feminine=fem, genitive=gen)
        if nxt == "тысячу" and n % 10 == 1 and n % 100 != 11:
            words = words[: -len("одна")] + "одну"  # accusative: «сорок одну тысячу»
        return words

    def rep2(m):
        w = rep(m)
        head = text[: m.start()].rstrip()
        if not head or head[-1] in ".!?…":  # sentence start: «Четырнадцатого августа ...»
            w = w[:1].upper() + w[1:]
        return w

    return _NUM.sub(rep2, text)
