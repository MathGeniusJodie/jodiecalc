"""Fast, dependency-free evaluator for plain numeric expressions like ``4+5`` or ``sin(pi/4)^2``.

Anything involving a free variable (or a construct this parser doesn't know) raises
``FastMathError`` so the caller can fall through to the sympy-based algebra layer.
"""
from __future__ import annotations

import math
import re

__all__ = ["FastMathError", "evaluate", "format_number"]


class FastMathError(Exception):
    """Raised whenever the expression can't be (or wasn't) evaluated by the fast path."""


_TOKEN_RE = re.compile(
    r"""
      (?P<NUM>\d+\.\d+(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|\d+(?:[eE][+-]?\d+)?)
    | (?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
    | (?P<POW>\*\*|\^)
    | (?P<OP>[+\-*/%(),!])
    | (?P<WS>\s+)
    | (?P<OTHER>.)
    """,
    re.VERBOSE,
)

CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau, "inf": math.inf, "nan": math.nan}


def _fact(val):
    """Factorial, extended to non-integers via the gamma function (same as the postfix ``!``)."""
    if isinstance(val, int) or (isinstance(val, float) and val.is_integer()):
        n = int(val)
        if n < 0:
            raise FastMathError("factorial of a negative number")
        return math.factorial(n)
    return math.gamma(val + 1)


_FUNCS1 = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "asinh": math.asinh, "acosh": math.acosh, "atanh": math.atanh,
    "sqrt": math.sqrt, "exp": math.exp,
    "ln": math.log, "log10": math.log10, "log2": math.log2,
    "abs": abs, "floor": math.floor, "ceil": math.ceil, "round": round,
    "factorial": _fact, "gamma": math.gamma,
    "degrees": math.degrees, "radians": math.radians,
    "sign": lambda x: float((x > 0) - (x < 0)),
    "cbrt": lambda x: math.copysign(abs(x) ** (1 / 3), x),
}
_FUNCS2 = {"atan2": math.atan2, "hypot": math.hypot}
_VARIADIC = {"min": min, "max": max, "gcd": math.gcd, "lcm": math.lcm}


def _eval_call(name, args):
    if name == "log":
        if len(args) == 1:
            return math.log(args[0])
        if len(args) == 2:
            return math.log(args[0], args[1])
        raise FastMathError("log takes 1 or 2 arguments")
    if name in _VARIADIC:
        if not args:
            raise FastMathError(f"{name} needs at least 1 argument")
        return _VARIADIC[name](*args)
    if name in _FUNCS1:
        if len(args) != 1:
            raise FastMathError(f"{name} takes exactly 1 argument")
        return _FUNCS1[name](args[0])
    if name in _FUNCS2:
        if len(args) != 2:
            raise FastMathError(f"{name} takes exactly 2 arguments")
        return _FUNCS2[name](*args)
    raise FastMathError(f"unknown identifier {name!r}")


def _tokenize(text):
    tokens = []
    for m in _TOKEN_RE.finditer(text):
        kind = m.lastgroup
        if kind == "WS":
            continue
        if kind == "OTHER":
            raise FastMathError(f"unsupported character {m.group()!r}")
        tokens.append((kind, m.group()))
    return tokens


class _Parser:
    def __init__(self, tokens):
        self.toks = tokens
        self.i = 0

    def _peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def _advance(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def _expect_op(self, text):
        t = self._peek()
        if t is None or t[0] != "OP" or t[1] != text:
            raise FastMathError(f"expected {text!r}, near {t}")
        return self._advance()

    def _at_atom_start(self):
        t = self._peek()
        return t is not None and (t[0] in ("NUM", "IDENT") or (t[0] == "OP" and t[1] == "("))

    def parse(self):
        val = self.expression()
        if self._peek() is not None:
            raise FastMathError(f"unexpected trailing input near {self._peek()}")
        return val

    def expression(self):
        val = self.term()
        while True:
            t = self._peek()
            if t and t[0] == "OP" and t[1] in ("+", "-"):
                self._advance()
                rhs = self.term()
                val = val + rhs if t[1] == "+" else val - rhs
            else:
                return val

    def term(self):
        val = self.unary()
        while True:
            t = self._peek()
            if t and t[0] == "OP" and t[1] in ("*", "/", "%"):
                self._advance()
                rhs = self.unary()
                if t[1] == "*":
                    val = val * rhs
                elif t[1] == "/":
                    val = val / rhs
                else:
                    val = math.fmod(val, rhs)
            elif self._at_atom_start():
                val = val * self.unary()
            else:
                return val

    def unary(self):
        t = self._peek()
        if t and t[0] == "OP" and t[1] in ("+", "-"):
            self._advance()
            val = self.unary()
            return val if t[1] == "+" else -val
        return self.power()

    def power(self):
        val = self.postfix()
        t = self._peek()
        if t and t[0] == "POW":
            self._advance()
            rhs = self.unary()
            return val ** rhs
        return val

    def postfix(self):
        val = self.atom()
        while True:
            t = self._peek()
            if t and t[0] == "OP" and t[1] == "!":
                self._advance()
                val = _fact(val)
            else:
                return val

    def atom(self):
        t = self._peek()
        if t is None:
            raise FastMathError("unexpected end of expression")
        if t[0] == "NUM":
            self._advance()
            return float(t[1]) if any(c in t[1] for c in ".eE") else int(t[1])
        if t[0] == "OP" and t[1] == "(":
            self._advance()
            val = self.expression()
            self._expect_op(")")
            return val
        if t[0] == "IDENT":
            self._advance()
            name = t[1]
            nxt = self._peek()
            if nxt and nxt[0] == "OP" and nxt[1] == "(":
                self._advance()
                args = []
                if not (self._peek() and self._peek() == ("OP", ")")):
                    args.append(self.expression())
                    while self._peek() and self._peek() == ("OP", ","):
                        self._advance()
                        args.append(self.expression())
                self._expect_op(")")
                return _eval_call(name, args)
            if name in CONSTANTS:
                return CONSTANTS[name]
            raise FastMathError(f"unknown identifier {name!r}")
        raise FastMathError(f"unexpected token {t}")


def evaluate(text):
    """Evaluate a plain numeric expression, returning an int, float, or complex."""
    tokens = _tokenize(text)
    if not tokens:
        raise FastMathError("empty expression")
    try:
        return _Parser(tokens).parse()
    except FastMathError:
        raise
    except ZeroDivisionError as e:
        raise FastMathError("division by zero") from e
    except (ValueError, OverflowError, TypeError) as e:
        raise FastMathError(str(e)) from e


def format_number(val):
    """Render a number the way a calculator should: no ``9.0``, no float noise."""
    if isinstance(val, complex):
        if abs(val.imag) < 1e-12:
            return format_number(val.real)
        re_part = format_number(val.real) if abs(val.real) >= 1e-12 else "0"
        sign = "+" if val.imag >= 0 else "-"
        return f"{re_part} {sign} {format_number(abs(val.imag))}i"
    if isinstance(val, float):
        if math.isinf(val):
            return "inf" if val > 0 else "-inf"
        if math.isnan(val):
            return "nan"
        if val.is_integer() and abs(val) < 1e16:
            return str(int(val))
        return f"{val:.10g}"
    return str(val)
