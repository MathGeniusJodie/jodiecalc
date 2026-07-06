"""Sympy-backed algebra: parsing, simplify, diff, integrate, solve."""
from __future__ import annotations

import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

__all__ = ["AlgebraError", "to_sympy", "resolve_var", "do_simplify", "do_diff", "do_integrate", "do_solve", "do_eval"]

_TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application, convert_xor)

# sympy's default parser namespace already exposes sin/cos/sqrt/pi/... (equivalent to
# `from sympy import *`); these are the extra aliases a calculator user expects.
_LOCAL_DICT = {"ln": sympy.log, "e": sympy.E, "i": sympy.I}


class AlgebraError(Exception):
    pass


def to_sympy(text):
    text = text.strip()
    if not text:
        raise AlgebraError("empty expression")
    try:
        return parse_expr(text, transformations=_TRANSFORMATIONS, local_dict=_LOCAL_DICT, evaluate=True)
    except Exception as e:
        raise AlgebraError(f"could not parse {text!r}: {e}") from e


def resolve_var(expr, var_hint=None):
    if var_hint:
        return sympy.Symbol(var_hint)
    free = sorted(expr.free_symbols, key=lambda s: s.name)
    if not free:
        raise AlgebraError("no variable to work with; specify one explicitly (e.g. --var x)")
    if len(free) == 1:
        return free[0]
    for s in free:
        if s.name == "x":
            return s
    names = ", ".join(s.name for s in free)
    raise AlgebraError(f"multiple variables ({names}); specify one with --var")


def do_simplify(text):
    expr = to_sympy(text)
    try:
        return sympy.simplify(expr)
    except Exception as e:
        raise AlgebraError(str(e)) from e


def do_diff(text, var=None, order=1):
    expr = to_sympy(text)
    sym = resolve_var(expr, var)
    try:
        return sympy.diff(expr, sym, order)
    except Exception as e:
        raise AlgebraError(str(e)) from e


def do_integrate(text, var=None):
    expr = to_sympy(text)
    sym = resolve_var(expr, var)
    try:
        result = sympy.integrate(expr, sym)
    except Exception as e:
        raise AlgebraError(str(e)) from e
    if result.has(sympy.Integral):
        raise AlgebraError("sympy could not evaluate this integral in closed form")
    return result


# Longer operators first so e.g. "<=" is matched whole, not split on the "=" inside it.
_RELATIONAL_OPS = (
    ("==", sympy.Eq), ("!=", sympy.Ne),
    ("<=", sympy.Le), (">=", sympy.Ge),
    ("<", sympy.Lt), (">", sympy.Gt),
    ("=", sympy.Eq),
)


def _parse_equation(text):
    text = text.strip()
    for op, rel in _RELATIONAL_OPS:
        if op in text:
            lhs, rhs = text.split(op, 1)
            return rel(to_sympy(lhs), to_sympy(rhs))
    return sympy.Eq(to_sympy(text), to_sympy("0"))


def do_solve(text, var=None):
    eq = _parse_equation(text)
    sym = resolve_var(eq, var)
    try:
        solutions = sympy.solve(eq, sym)
    except Exception as e:
        raise AlgebraError(str(e)) from e
    return sym, solutions


def do_eval(text):
    return do_simplify(text)
