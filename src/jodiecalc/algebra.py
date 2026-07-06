"""Sympy-backed algebra: parsing, simplify, diff, integrate, solve."""
from __future__ import annotations

import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

__all__ = [
    "AlgebraError", "to_sympy", "resolve_var", "substitute_context", "resolve_working_var",
    "do_simplify", "do_diff", "do_integrate", "do_solve", "do_eval", "do_limit",
]

_TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application, convert_xor)

# sympy's default parser namespace already exposes sin/cos/sqrt/pi/... (equivalent to
# `from sympy import *`); these are the extra aliases a calculator user expects.
# "ans" is here so the parser's auto-split-unknown-identifiers behavior (which would
# otherwise read it as a*n*s) recognizes it as one name -- the REPL binds it to the
# value of the last result.
_LOCAL_DICT = {"ln": sympy.log, "e": sympy.E, "i": sympy.I, "ans": sympy.Symbol("ans")}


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


def substitute_context(expr, context, protect=None):
    """Fold in REPL session variables (assignments and ``ans``), leaving the
    symbol named by ``protect`` (the one the caller is differentiating/solving/
    taking a limit for) untouched even if it happens to also be assigned."""
    if not context:
        return expr
    subs = {sympy.Symbol(name): value for name, value in context.items() if name != protect}
    return expr.subs(subs) if subs else expr


def resolve_working_var(expr, var, context):
    """Decide which symbol a diff/integrate/solve/limit request is "for", and fold
    in any other known session variables.

    An explicit ``--var``/``for x`` hint always wins. Otherwise, try substituting
    the *whole* context in first: if that collapses the expression down to exactly
    one free symbol, that's clearly the one being asked about (this is what makes
    `z = 50` then `solve z + w = 20` resolve `w` automatically). If it doesn't
    narrow things down that way, fall back to picking the variable from the raw,
    pre-substitution expression -- same ambiguous-request error as without a
    session at all -- and protect that one symbol from being substituted away.
    """
    if var:
        sym = resolve_var(expr, var)
        return sym, substitute_context(expr, context, protect=sym.name)
    if context:
        candidate = substitute_context(expr, context)
        free = candidate.free_symbols
        if len(free) == 1:
            return next(iter(free)), candidate
    sym = resolve_var(expr, None)
    return sym, substitute_context(expr, context, protect=sym.name)


def do_simplify(text, context=None):
    expr = to_sympy(text)
    expr = substitute_context(expr, context)
    try:
        return sympy.simplify(expr)
    except Exception as e:
        raise AlgebraError(str(e)) from e


def do_diff(text, var=None, order=1, context=None):
    expr = to_sympy(text)
    sym, expr = resolve_working_var(expr, var, context)
    try:
        return sympy.diff(expr, sym, order)
    except Exception as e:
        raise AlgebraError(str(e)) from e


def do_integrate(text, var=None, context=None):
    expr = to_sympy(text)
    sym, expr = resolve_working_var(expr, var, context)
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


def do_solve(text, var=None, context=None):
    eq = _parse_equation(text)
    sym, eq = resolve_working_var(eq, var, context)
    try:
        solutions = sympy.solve(eq, sym)
    except Exception as e:
        raise AlgebraError(str(e)) from e
    return sym, solutions


def do_eval(text, context=None):
    return do_simplify(text, context)


# sympy.limit's dir: '+' (from above), '-' (from below), or '+-' (both sides must
# agree). '+-' is the closer match to how a calculator user reads "the limit".
_INF_ALIASES = {
    "infinity": sympy.oo, "inf": sympy.oo, "oo": sympy.oo,
    "-infinity": -sympy.oo, "-inf": -sympy.oo, "-oo": -sympy.oo,
}


def _parse_limit_point(text):
    text = text.strip()
    direction = None
    if len(text) > 1 and text[-1] in "+-":
        # trailing sign denotes a one-sided approach, e.g. "0+" or "1-"
        direction = text[-1]
        text = text[:-1].strip()
    low = text.lower()
    if low in _INF_ALIASES:
        return _INF_ALIASES[low], direction
    return to_sympy(text), direction


def do_limit(text, var=None, point=None, direction=None, context=None):
    if not point:
        raise AlgebraError("a limit point is required, e.g. 'as x -> 0' or --point 0")
    expr = to_sympy(text)
    sym, expr = resolve_working_var(expr, var, context)
    pt, point_dir = _parse_limit_point(str(point))
    try:
        return sympy.limit(expr, sym, pt, dir=direction or point_dir or "+-")
    except Exception as e:
        raise AlgebraError(str(e)) from e
