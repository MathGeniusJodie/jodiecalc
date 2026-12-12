"""Fast, dependency-free evaluator for plain numeric expressions like ``4+5`` or ``sin(pi/4)^2``.

Anything involving a free variable (or a construct this parser doesn't know) raises
``FastMathError`` so the caller can fall through to the sympy-based algebra layer.
"""
from __future__ import annotations

import math
import operator
import re

from ._lazy import lazy_import
from .errors import DomainError, FastMathError

__all__ = ["FastMathError", "evaluate", "function_of_x", "format_number", "FUNCTION_NAMES", "NUMBER", "RADIX_INTEGER"]

statistics = lazy_import("statistics")


# Regex fragments, shared so that every layer agrees on what a number looks like.
NUMBER = r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
RADIX_INTEGER = r"0[xX][0-9a-fA-F]+|0[bB][01]+|0[oO][0-7]+"

_TOKEN_RE = re.compile(
    rf"""
      (?P<NUM>{RADIX_INTEGER}|{NUMBER})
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
    "arcsin": math.asin, "arccos": math.acos, "arctan": math.atan,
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
_FUNCS2 = {"atan2": math.atan2, "hypot": math.hypot, "binomial": math.comb, "mod": operator.mod}
_VARIADIC = {
    "min": min, "max": max, "gcd": math.gcd, "lcm": math.lcm,
    "mean": lambda *xs: statistics.mean(xs), "median": lambda *xs: statistics.median(xs),
    "stdev": lambda *xs: statistics.stdev(xs), "variance": lambda *xs: statistics.variance(xs),
}
FUNCTION_NAMES = frozenset({"log", *_FUNCS1, *_FUNCS2, *_VARIADIC})


def _eval_call(name, args):
    if name == "log":
        if len(args) in (1, 2):
            return math.log(*args)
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
    def __init__(self, tokens, names):
        self.toks = tokens
        self.names = names
        self.i = 0

    def _peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def _advance(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def _match(self, kind, *texts):
        t = self._peek()
        if t and t[0] == kind and (not texts or t[1] in texts):
            self._advance()
            return t[1]
        return None

    def _expect_op(self, text):
        if not self._match("OP", text):
            raise FastMathError(f"expected {text!r}, near {self._peek()}")

    def _at_atom_start(self):
        t = self._peek()
        return t is not None and (t[0] in ("NUM", "IDENT") or t == ("OP", "("))

    def parse(self):
        val = self.expression()
        if self._peek() is not None:
            raise FastMathError(f"unexpected trailing input near {self._peek()}")
        return val

    def expression(self):
        val = self.term()
        while op := self._match("OP", "+", "-"):
            rhs = self.term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def term(self):
        val = self.unary()
        while True:
            if op := self._match("OP", "*", "/", "%"):
                rhs = self.unary()
                if op == "*":
                    val = val * rhs
                elif op == "/":
                    val = val / rhs
                else:
                    val = val % rhs  # floored like sympy's Mod, and exact for big integers
            elif self._at_atom_start():
                val = val * self.unary()
            else:
                return val

    def unary(self):
        if op := self._match("OP", "+", "-"):
            val = self.unary()
            return val if op == "+" else -val
        return self.power()

    def power(self):
        val = self.postfix()
        return val ** self.unary() if self._match("POW") else val

    def postfix(self):
        val = self.atom()
        while self._match("OP", "!"):
            val = _fact(val)
        return val

    def atom(self):
        if num := self._match("NUM"):
            if num[:2].lower() in ("0x", "0b", "0o"):
                return int(num, 0)
            return float(num) if any(c in num for c in ".eE") else int(num)
        if self._match("OP", "("):
            val = self.expression()
            self._expect_op(")")
            return val
        if name := self._match("IDENT"):
            if self._match("OP", "("):
                args = []
                if self._peek() != ("OP", ")"):
                    args.append(self.expression())
                    while self._match("OP", ","):
                        args.append(self.expression())
                self._expect_op(")")
                return _eval_call(name, args)
            if name in self.names:
                return self.names[name]
            raise FastMathError(f"unknown identifier {name!r}")
        if self._peek() is None:
            raise FastMathError("unexpected end of expression")
        raise FastMathError(f"unexpected token {self._peek()}")


def _run(tokens, names):
    try:
        return _Parser(tokens, names).parse()
    except ZeroDivisionError as e:
        raise DomainError("division by zero") from e
    except (ValueError, OverflowError, TypeError) as e:
        raise DomainError(str(e)) from e


def evaluate(text):
    """Evaluate a plain numeric expression, returning an int, float, or complex."""
    tokens = _tokenize(text)
    if not tokens:
        raise FastMathError("empty expression")
    return _run(tokens, CONSTANTS)


def function_of_x(text):
    """Turn an expression in ``x`` into a numeric function.

    Calling it raises ``DomainError`` where the expression is undefined, and any other
    ``FastMathError`` if the expression is something this parser can't handle."""
    tokens = _tokenize(text)
    return lambda x: _run(tokens, {**CONSTANTS, "x": x})


def format_number(val, digits=10):
    """Render a number the way a calculator should: no ``9.0``, no float noise."""
    if isinstance(val, complex):
        if abs(val.imag) < 1e-12:
            return format_number(val.real, digits)
        re_part = format_number(val.real, digits) if abs(val.real) >= 1e-12 else "0"
        sign = "+" if val.imag >= 0 else "-"
        return f"{re_part} {sign} {format_number(abs(val.imag), digits)}i"
    if isinstance(val, float):
        if math.isinf(val):
            return "inf" if val > 0 else "-inf"
        if math.isnan(val):
            return "nan"
        if val.is_integer() and abs(val) < 1e16:
            return str(int(val))
        return f"{val:.{digits}g}"
    return str(val)
