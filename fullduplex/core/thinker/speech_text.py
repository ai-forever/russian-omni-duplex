"""Normalize Russian text for speech. Expand units before transliterating Latin words, then verbalize symbols, dates and numbers."""

import re

from .ru_numbers import cardinal, plural, verbalize

# ---------------------------------------------------------------- Latin
_PRONUNCIATIONS = {  # frequent names, as Russians say them; anything else is transliterated
    "iphone": "айфон",
    "ipad": "айпад",
    "google": "гугл",
    "apple": "эппл",
    "microsoft": "майкрософт",
    "windows": "виндоус",
    "android": "андроид",
    "youtube": "ютуб",
    "telegram": "телеграм",
    "whatsapp": "вотсап",
    "instagram": "инстаграм",
    "facebook": "фейсбук",
    "twitter": "твиттер",
    "wi-fi": "вай-фай",
    "wifi": "вайфай",
    "bluetooth": "блютус",
    "pro": "про",
    "max": "макс",
    "plus": "плюс",
    "mini": "мини",
    "ok": "окей",
    "okay": "окей",
    "hello": "хеллоу",
    "the": "зе",
    "and": "энд",
    "chatgpt": "чат джи-пи-ти",
    "openai": "опен эй-ай",
    "tesla": "тесла",
    "samsung": "самсунг",
    "nasa": "наса",
    "covid": "ковид",
    "online": "онлайн",
    "email": "имейл",
    "e-mail": "имейл",
    "it": "ай-ти",
    "yandex": "яндекс",
    "sber": "сбер",
    "gigachat": "гигачат",
    "python": "пайтон",
    "java": "джава",
    "linux": "линукс",
    "netflix": "нетфликс",
}
_LETTERS = {
    "a": "эй",
    "b": "би",
    "c": "си",
    "d": "ди",
    "e": "и",
    "f": "эф",
    "g": "джи",
    "h": "эйч",
    "i": "ай",
    "j": "джей",
    "k": "кей",
    "l": "эл",
    "m": "эм",
    "n": "эн",
    "o": "оу",
    "p": "пи",
    "q": "кью",
    "r": "ар",
    "s": "эс",
    "t": "ти",
    "u": "ю",
    "v": "ви",
    "w": "дабл-ю",
    "x": "экс",
    "y": "уай",
    "z": "зед",
}
_VARIABLE_NAMES = {
    "x": "икс",
    "y": "игрек",
    "z": "зет",
    "a": "а",
    "b": "бэ",
    "c": "цэ",
    "n": "эн",
    "k": "ка",
    "m": "эм",
    "t": "тэ",
}
_DIGRAPHS = [
    ("sch", "ш"),
    ("tch", "ч"),
    ("sh", "ш"),
    ("ch", "ч"),
    ("th", "т"),
    ("ph", "ф"),
    ("ck", "к"),
    ("oo", "у"),
    ("ee", "и"),
    ("ea", "и"),
    ("ou", "ау"),
    ("kh", "х"),
    ("zh", "ж"),
    ("ts", "ц"),
    ("ya", "я"),
    ("yu", "ю"),
    ("yo", "ё"),
    ("qu", "кв"),
    ("wh", "в"),
    ("ai", "эй"),
    ("ay", "эй"),
    ("ey", "эй"),
    ("oy", "ой"),
    ("igh", "ай"),
]
_SINGLE = {
    "a": "а",
    "b": "б",
    "c": "к",
    "d": "д",
    "e": "е",
    "f": "ф",
    "g": "г",
    "h": "х",
    "i": "и",
    "j": "дж",
    "k": "к",
    "l": "л",
    "m": "м",
    "n": "н",
    "o": "о",
    "p": "п",
    "q": "к",
    "r": "р",
    "s": "с",
    "t": "т",
    "u": "у",
    "v": "в",
    "w": "в",
    "x": "кс",
    "y": "и",
    "z": "з",
}
_LATIN_WORD = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")


def _transliterate(w):
    s, out, i = w.lower(), [], 0
    while i < len(s):
        for a, b in _DIGRAPHS:
            if s.startswith(a, i):
                out.append(b)
                i += len(a)
                break
        else:
            ch = s[i]
            if ch == "c" and i + 1 < len(s) and s[i + 1] in "eiy":
                out.append("с")
            elif ch == "e" and i == len(s) - 1 and len(s) > 3:
                pass  # a silent final e: «Google»-style words
            elif ch == "y" and i == 0:
                out.append("й")
            else:
                out.append(_SINGLE.get(ch, ch))
            i += 1
    return "".join(out)


def _pronounce_latin(m):
    w = m.group(0)
    low = w.lower()
    if low in _PRONUNCIATIONS:
        return _PRONUNCIATIONS[low]
    if len(w) == 1:  # a variable or a single letter: «икс», «игрек»
        return _VARIABLE_NAMES.get(low, _LETTERS.get(low, w))
    if w.isupper() and len(w) <= 4:  # an acronym: letter by letter, «би-би-си»
        return "-".join(_LETTERS.get(c, c) for c in low)
    return "-".join(_transliterate(p) for p in re.split(r"[-']", w))


# ---------------------------------------------------------------- symbols and units next to numbers
_QUANTITY = r"\d[\d  ]*(?:[.,]\d+)?"
_UNITS = [  # (pattern after the number, plural forms); the number itself is verbalized later
    (r"\s*°\s*F\b", ("градус по Фаренгейту", "градуса по Фаренгейту", "градусов по Фаренгейту")),
    (r"\s*°\s*[CС]\b", ("градус", "градуса", "градусов")),
    (r"\s*°", ("градус", "градуса", "градусов")),
    (r"\s*км/ч", ("километр в час", "километра в час", "километров в час")),
    (r"\s*км\b", ("километр", "километра", "километров")),
    (r"\s*кг\b", ("килограмм", "килограмма", "килограммов")),
    (r"\s*см\b", ("сантиметр", "сантиметра", "сантиметров")),
    (r"\s*мм\b", ("миллиметр", "миллиметра", "миллиметров")),
    (r"\s*мин\b\.?", ("минута", "минуты", "минут")),
    (r"\s*ч\b\.?", ("час", "часа", "часов")),
    (r"\s*руб\b\.?", ("рубль", "рубля", "рублей")),
    (r"\s*₽", ("рубль", "рубля", "рублей")),
    (r"\s*\$", ("доллар", "доллара", "долларов")),
    (r"\s*€", ("евро", "евро", "евро")),
]
_SYMBOLS = [
    (r"\s*=\s*", " равно "),
    (r"\s*\+\s*", " плюс "),
    (r"(?<=\d)\s*[×*]\s*(?=\d)", " умножить на "),
    (r"(?<=\d)\s*:\s*(?=\d)", " разделить на "),
    (r"№\s*", "номер "),
    (r"&", " и "),
    (r"\s*%", "%"),
    (r"(?<=\d)\s*/\s*(?=\d)", " дробь "),
]


def _expand_units(text):
    for pat, forms in _UNITS:

        def rep(m, forms=forms):
            raw = m.group(1)
            if "." in raw or "," in raw:
                return f"{raw} {forms[1]}"
            return f"{raw} {plural(int(raw.replace(' ', '')), forms)}"

        text = re.sub(rf"({_QUANTITY}){pat}", rep, text)
    return text


# ---------------------------------------------------------------- years: «в 1961 году» -> «в тысяча девятьсот шестьдесят первом году»
_ORD_STEM = {
    1: "перв",
    2: "втор",
    3: "трет",
    4: "четвёрт",
    5: "пят",
    6: "шест",
    7: "седьм",
    8: "восьм",
    9: "девят",
    10: "десят",
    11: "одиннадцат",
    12: "двенадцат",
    13: "тринадцат",
    14: "четырнадцат",
    15: "пятнадцат",
    16: "шестнадцат",
    17: "семнадцат",
    18: "восемнадцат",
    19: "девятнадцат",
    20: "двадцат",
    30: "тридцат",
    40: "сороков",
    50: "пятидесят",
    60: "шестидесят",
    70: "семидесят",
    80: "восьмидесят",
    90: "девяност",
    100: "сот",
    200: "двухсот",
    300: "трёхсот",
    400: "четырёхсот",
    500: "пятисот",
    600: "шестисот",
    700: "семисот",
    800: "восьмисот",
    900: "девятисот",
    1000: "тысячн",
    2000: "двухтысячн",
}
_STRESSED = {2, 6, 7, 8, 40}  # второй, шестой, седьмой, восьмой, сороковой


def _ordinal(n, case):
    """Masculine ordinal of n in case 'nom' / 'gen' / 'prep' («шестьдесят первом»)."""
    if n % 100 and n % 100 < 20:
        last = n % 100
    elif n % 10:
        last = n % 10
    elif n % 100:
        last = n % 100
    elif n % 1000:
        last = n % 1000
    else:
        last = n if n in (1000, 2000) else 1000
    head = n - last
    stem = _ORD_STEM[last]
    if last == 3:
        end = {"nom": "ий", "gen": "ьего", "prep": "ьем"}[case]
    else:
        end = {"nom": "ой" if last in _STRESSED else "ый", "gen": "ого", "prep": "ом"}[case]
    words = (cardinal(head) + " " if head else "") + stem + end
    return re.sub(r"^одна тысяча ", "тысяча ", words)


def _expand_years(text):
    def rep(m):
        n, word = int(m.group(1)), m.group(2).lower()
        case = (
            "prep" if word in ("году", "годах") else "gen" if word in ("года", "годов") else "nom"
        )
        return f"{_ordinal(n, case)} {m.group(2)}"

    return re.sub(r"(?<![\d.,])(\d{3,4})\s+(год[а-я]*)", rep, text)


_TENS_HUNDREDS = (
    "двадцать",
    "тридцать",
    "сорок",
    "пятьдесят",
    "шестьдесят",
    "семьдесят",
    "восемьдесят",
    "девяносто",
    "сто",
    "двести",
    "триста",
    "четыреста",
    "пятьсот",
    "шестьсот",
    "семьсот",
    "восемьсот",
    "девятьсот",
)
_ONE_THOUSAND = re.compile(
    "".join(f"(?<!{w} )" for w in _TENS_HUNDREDS) + r"\b([Оо])дна тысяча\b", re.I
)


def to_speech(text: str) -> str:
    """Return a pronounceable rendering of the supplied text."""
    # A newline can merge with the previous punctuation into a single tokenizer ID.
    # Remove list markers while line boundaries are still visible. Preserve signs in -5.
    text = text.replace("\r", "\n")
    text = re.sub(r"(?m)^[^\S\n]*[-*•](?=\s|$)", "", text)
    # Separate numeric list items before they can be read as groups of thousands.
    text = re.sub(r"(?<=\d)[^\S\n]*\n\s*(?=\d)", ", ", text)
    text = " ".join(text.split())
    text = re.sub(r"(?<![\w\d])-(?=\d)", "минус ", text)  # «-5» -> «минус 5»
    text = re.sub(r"(?<=\b[A-Za-z])-(?=\d)", " минус ", text)
    text = re.sub(r"(?<=[A-Za-z])-(?=\d)", " ", text)  # «COVID-19» -> «COVID 19»
    # A compact HH:MM denotes clock time. Spaced colons remain division.
    text = re.sub(
        r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?!\d)",
        lambda m: m[1] + " " + ("ноль " if m[2].startswith("0") else "") + m[2],
        text,
    )
    text = _expand_units(text)  # before Latin: «°C» is a unit, not the variable «цэ»
    text = _LATIN_WORD.sub(_pronounce_latin, text)
    for pat, rep in _SYMBOLS:
        text = re.sub(pat, rep, text)
    text = _expand_years(text)
    text = verbalize(text)
    text = _ONE_THOUSAND.sub(
        lambda m: "Тысяча" if m.group(1) == "О" else "тысяча", text
    )  # «тысяча девятьсот», not «одна тысяча»
    return re.sub(r"  +", " ", text)


def stable_end(text: str) -> int:
    """Return a raw text offset before the unfinished word or numeric expression."""
    end = 0
    for match in re.finditer(r"\S+", text):
        if match.end() == len(text):
            break
        word = match.group()
        # A following word can complete a unit or change the case of a number.
        if re.search(r"\d", word) or word in {"°", "+", "=", "*", "×", ":", "/", "№", "-", "•"}:
            continue
        end = match.end()
    return end
