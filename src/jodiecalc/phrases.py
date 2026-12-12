"""Rewrites the way people phrase maths into the notation the parsers understand.

Only plain string work happens here, so it costs nothing at startup."""
from __future__ import annotations

import re

from .fastmath import FUNCTION_NAMES

__all__ = ["clean", "rewrite", "looks_like_quantity", "degrees_to_radians"]

_SYMBOLS = str.maketrans({
    "×": "*", "·": "*", "⋅": "*", "∙": "*", "÷": "/", "−": "-", "–": "-", "—": "-",
    "π": " pi ", "∞": " oo ", "≤": "<=", "≥": ">=", "≠": "!=",
    "“": '"', "”": '"', "‘": "'", "’": "'", " ": " ", " ": " ",
})
_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_SUPERSCRIPT_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+")
_ROOT_RE = re.compile(r"√\s*(\d+\.?\d*|[^\W\d]\w*(?:\([^()]*\))?|(?=\())")

_LEAD_IN_RE = re.compile(
    r"^(?:(?:please|calculate|compute|evaluate|what\s+is|what\s+are|what's|whats|"
    r"find(?=\s+the\b)|tell\s+me)\s+)+(?:the\s+(?=\w))?|^the\s+(?=\w)", re.I
)
_WORD_RE = re.compile(r"[^\W\d]\w*")
# gamma and tau are also Greek letters, where the capital is a different symbol.
_CASE_INSENSITIVE = (FUNCTION_NAMES | {"pi"}) - {"gamma"}
# "sinx" for sin(x). The lookahead leaves real names like "sinh" alone.
_GLUED_ARGUMENT_RE = re.compile(
    r"(?<![^\W\d])(arcsin|arccos|arctan|asin|acos|atan|sinh|cosh|tanh|sin|cos|tan|sec|csc|cot|"
    r"sqrt|exp|log|ln)([xyzθ])(?!\w)"
)
_GLUED_PI_RE = re.compile(r"(?<![^\W\d])pi([xyzrθ])(?!\w)")


def clean(text):
    """Normalise notation in ways that can't change the meaning."""
    text = _SUPERSCRIPT_RE.sub(lambda m: f"^({m.group().translate(_SUPERSCRIPTS)})", text)
    text = _ROOT_RE.sub(lambda m: f"sqrt({m.group(1)})" if m.group(1) else "sqrt", text)
    text = text.translate(_SYMBOLS).strip()
    text = re.sub(r"\s*[?=]+$", "", text)
    text = _LEAD_IN_RE.sub("", text)
    text = _WORD_RE.sub(lambda m: m.group().lower() if m.group().lower() in _CASE_INSENSITIVE else m.group(), text)
    text = _GLUED_ARGUMENT_RE.sub(r"\1(\2)", text)
    text = _GLUED_PI_RE.sub(r"pi*\1", text)
    if text.count("|") == 2:
        text = re.sub(r"\|([^|]+)\|", r"abs(\1)", text)
    return text.strip()


_FUNCTION_PHRASES = {
    r"square\s+root": "sqrt", "sqrt": "sqrt", r"cube\s+root": "cbrt",
    "sine": "sin", "sin": "sin", "cosine": "cos", "cos": "cos", "tangent": "tan", "tan": "tan",
    "factorial": "factorial", r"absolute\s+value": "abs",
    r"natural\s+log(?:arithm)?": "ln", "ln": "ln", "log(?:arithm)?": "log",
}
_LIST_PHRASES = {
    "mean|average": "mean", "median": "median", "variance": "variance",
    r"standard\s+deviation|stdev|std\s+dev": "stdev",
    r"gcd|gcf|hcf|greatest\s+common\s+(?:divisor|factor)": "gcd",
    r"lcm|(?:least|lowest)\s+common\s+multiple": "lcm",
    "max(?:imum)?|largest|biggest": "max", "min(?:imum)?|smallest": "min",
}
_LOG_BASE_RE = re.compile(r"\blog(?:arithm)?\s+base\s+(\w+)\s+(?:of\s+)?", re.I)
_OPERAND = r"(?:[\w.]+!?(?:\([^()]*\))?|\([^()]*\))"

_REWRITES = [(re.compile(pattern, re.I), repl) for pattern, repl in (
    (r"^how\s+many\s+(.+?)\s+(?:(?:are|is)\s+)?(?:there\s+)?in\s+(?:an?\s+|one\s+)?(?=\d)(.+)$", r"\2 to \1"),
    (r"^how\s+many\s+(.+?)\s+(?:(?:are|is)\s+)?(?:there\s+)?in\s+(?:an?\s+|one\s+)?(.+)$", r"1 \2 to \1"),
    (r"^(\d+)\s+digits\s+of\s+(.+)$", r"N(\2, \1)"),
    (r"^(.+?)\s+to\s+(\d+)\s+(?:digits|significant\s+figures|sig\s*figs)$", r"N(\1, \2)"),
    (r"^is\s+(.+?)\s+(?:an?\s+)?prime(?:\s+number)?$", r"isprime(\1)"),
    (r"^(?:prime\s+)?(?:factors|factori[sz]ation)\s+of\s+", "factor "),
    (r"^divisors\s+of\s+(\w+)$", r"divisors(\1)"),
    (r"^(?:find\s+)?(?:the\s+)?(?:real\s+)?(?:roots?|zeros?|zeroes)\s+of\s+(?=.*[a-z])", "solve "),
    (r"^(?:find|solve\s+for)\s+([a-z]\w*)\s*(?:,|:|if|in|when|where|such\s+that|given(?:\s+that)?)\s+(.+=.+)$",
     r"solve \2 for \1"),
    (r"\s+from\s+the\s+(?:right|positive\s+side)$", "+"),
    (r"\s+from\s+the\s+(?:left|negative\s+side)$", "-"),
    (r"\s+(?:is\s+)?(?:equals?|equal\s+to)(?:\s+to)?\s+", " = "),
    (r"\s+(?:divided\s+by|over)\s+", " / "),
    (r"\s+(?:multiplied\s+by|times)\s+", " * "),
    (r"\s+plus\s+", " + "),
    (r"\s+minus\s+", " - "),
    (r"\s+(?:(?:raised\s+)?to\s+the\s+power\s+(?:of\s+)?|raised\s+to\s+)", "^"),
    (r"(?<=[\w)])\s+squared\b", "^2"),
    (r"(?<=[\w)])\s+cubed\b", "^3"),
    (r"(?<=[\w)])\s+mod(?:ulo)?\s+(?=[\w(+-])", " % "),
    (rf"({_OPERAND})\s+choose\s+({_OPERAND})", r"binomial(\1, \2)"),
    (rf"(\d+\.?\d*|\.\d+)\s*(?:%|percent\b)\s*of\s+({_OPERAND})", r"(\1/100)*\2"),
    # A % with nothing after it to divide by can't be a modulo.
    (r"(\d+\.?\d*|\.\d+)\s*%(?=\s*(?:$|[)*/^,]))", r"(\1/100)"),
)]

_THOUSANDS_RE = re.compile(r"(?<![\w.,])\d{1,3}(?:,\d{3})+(?![\w,])")
_OPERAND_END_RE = re.compile(r"\s(?:from|for|as|to|wrt|with|at|in|and)\s", re.I)


def _operand_end(text, start):
    """Where the operand of "square root of ..." stops: a clause, a comma or an unmatched bracket."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth < 0:
                return i
        elif depth == 0 and (text[i] == "," or _OPERAND_END_RE.match(text, i)):
            return i
    return len(text)


def _apply_function_phrases(text):
    for pattern, name in _LIST_PHRASES.items():
        m = re.match(rf"^(?:{pattern})\s+of\s+(.+)$", text, re.I)
        if m and (items := re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", m.group(1))) and len(items) > 1:
            return f"{name}({', '.join(items)})"
    # Innermost (last) first, so "square root of sine of x" nests.
    while matches := [
        (m, name) for pattern, name in _FUNCTION_PHRASES.items()
        for m in re.finditer(rf"\b(?:{pattern})\s+of\s+(?:the\s+)?", text, re.I)
    ]:
        m, name = max(matches, key=lambda match: (match[0].start(), match[0].end()))
        # "natural log of" also matches as "log of"; take the longer phrase ending at the same place.
        m, name = min((c for c in matches if c[0].end() == m.end()), key=lambda match: match[0].start())
        end = _operand_end(text, m.end())
        text = f"{text[: m.start()]}{name}({text[m.end(): end].strip()}){text[end:]}"
    return text


def _outside_brackets(text, pos):
    return text.count("(", 0, pos) <= text.count(")", 0, pos)


def rewrite(text):
    """Turn English phrasing into notation.

    This involves guessing, so callers should show the result if it differs."""
    is_list = re.match(rf"^(?:{'|'.join(_LIST_PHRASES)})\b", text, re.I)
    if not is_list:
        # Inside brackets a comma separates arguments: gcd(100,200).
        text = _THOUSANDS_RE.sub(
            lambda m: m.group().replace(",", "") if _outside_brackets(text, m.start()) else m.group(), text
        )
    while m := _LOG_BASE_RE.search(text):
        end = _operand_end(text, m.end())
        text = f"{text[: m.start()]}log({text[m.end(): end].strip()}, {m.group(1)}){text[end:]}"
    text = _apply_function_phrases(text)
    for pattern, repl in _REWRITES:
        text = pattern.sub(repl, text)
    if (missing := text.count("(") - text.count(")")) > 0:
        text += ")" * missing
    return text


# Abbreviations that after a number mean a unit, where "5 km" could also be read as 5*k*m.
_UNIT_AFTER_NUMBER_RE = re.compile(
    r"(?:\d|\))\s*(?:km|cm|mm|nm|um|µm|mi|ft|in|yd|kg|mg|lbs?|oz|ms|ns|hrs?|mins?|secs?|days?|"
    r"mph|kph|kmh|fps|rpm|[kMGT]?Hz|[kMG]?Wh?|kJ|[kMG]?eV|[kMh]?Pa|psi|atm|bar|BTU|[kKMGT]i?[bB]|"
    r"m[lL]|gal|cups?|tbsp|tsp|deg(?:rees?)?|rad|arcmin|arcsec|mol|°\s*[CF]?|"
    r"m/s|['\"])(?![A-Za-z])"
)
_CALL_RE = re.compile(r"[A-Za-z]\w*\s*\(")


def looks_like_quantity(text):
    """Whether text is more likely a physical quantity than algebra with one-letter variables."""
    return bool(_UNIT_AFTER_NUMBER_RE.search(text)) and not _CALL_RE.search(text)


def degrees_to_radians(text):
    """Make angles in degrees usable as function arguments: sin(30 degrees) or sin(30°)."""
    return re.sub(r"(\d+\.?\d*|\.\d+)\s*(?:°|deg(?:rees?)?\b)", r"(\1*pi/180)", text, flags=re.I)
