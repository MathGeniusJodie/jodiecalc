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
    "AlgebraError", "to_sympy", "resolve_var", "substitute_context", "substitute_functions",
    "resolve_working_var", "do_simplify", "do_diff", "do_integrate", "do_solve",
    "do_solve_system", "do_eval", "do_limit", "do_define",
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


def to_sympy(text, funcs=None):
    text = text.strip()
    if not text:
        raise AlgebraError("empty expression")
    local_dict = _LOCAL_DICT
    if funcs:
        # Without this, the parser's implicit-multiplication step can't tell a call
        # to a not-yet-known name from adjacent-symbol multiplication and reads
        # "f(3)" as "f*3" -- pre-registering the name as callable disambiguates it.
        local_dict = {**_LOCAL_DICT, **{name: sympy.Function(name) for name in funcs}}
    try:
        return parse_expr(text, transformations=_TRANSFORMATIONS, local_dict=local_dict, evaluate=True)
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
    symbol(s) named by ``protect`` (the one the caller is differentiating/solving/
    taking a limit for, or a user-defined function's parameters) untouched even
    if they happen to also be assigned."""
    if not context:
        return expr
    protected = {protect} if isinstance(protect, str) else set(protect or ())
    subs = {sympy.Symbol(name): value for name, value in context.items() if name not in protected}
    return expr.subs(subs) if subs else expr


def substitute_functions(expr, funcs):
    """Expand calls to session-defined functions (``f(x) = ...``) into their bodies.

    Loops so a function that calls another already-defined function (``g(x) = f(x) + 1``)
    resolves fully; the iteration cap guards against a self-referential definition looping
    forever instead of erroring cleanly."""
    if not funcs:
        return expr
    for _ in range(25):
        calls = [
            a for a in expr.atoms(sympy.core.function.AppliedUndef)
            if a.func.__name__ in funcs
        ]
        if not calls:
            return expr
        for call in calls:
            params, body = funcs[call.func.__name__]
            if len(call.args) != len(params):
                raise AlgebraError(
                    f"{call.func.__name__} takes {len(params)} argument(s), got {len(call.args)}"
                )
            subs = dict(zip((sympy.Symbol(p) for p in params), call.args))
            expr = expr.subs(call, body.subs(subs, simultaneous=True))
    raise AlgebraError("function definitions reference each other in a cycle")


def _prepare(text, funcs):
    return substitute_functions(to_sympy(text, funcs), funcs)


def do_define(body_text, params, context=None, funcs=None):
    """Parse a user-defined function body (the RHS of ``f(x) = ...``), expanding any
    functions it calls and folding in session variables other than its own parameters."""
    expr = _prepare(body_text, funcs)
    return substitute_context(expr, context, protect=params)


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


def do_simplify(text, context=None, funcs=None):
    expr = _prepare(text, funcs)
    expr = substitute_context(expr, context)
    try:
        return sympy.simplify(expr)
    except Exception as e:
        raise AlgebraError(str(e)) from e


def do_diff(text, var=None, order=1, context=None, funcs=None):
    expr = _prepare(text, funcs)
    sym, expr = resolve_working_var(expr, var, context)
    try:
        return sympy.diff(expr, sym, order)
    except Exception as e:
        raise AlgebraError(str(e)) from e


def _parse_bound_value(text):
    text = str(text).strip()
    low = text.lower()
    if low in _INF_ALIASES:
        return _INF_ALIASES[low]
    return to_sympy(text)


def do_integrate(text, var=None, context=None, funcs=None, lower=None, upper=None):
    if (lower is None) != (upper is None):
        raise AlgebraError("a definite integral needs both a lower and an upper bound")
    expr = _prepare(text, funcs)
    sym, expr = resolve_working_var(expr, var, context)
    try:
        if lower is not None:
            result = sympy.integrate(expr, (sym, _parse_bound_value(lower), _parse_bound_value(upper)))
        else:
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


def _parse_equation(text, funcs=None):
    text = text.strip()
    for op, rel in _RELATIONAL_OPS:
        if op in text:
            lhs, rhs = text.split(op, 1)
            return rel(_prepare(lhs, funcs), _prepare(rhs, funcs))
    return sympy.Eq(_prepare(text, funcs), to_sympy("0"))


def _try_numeric_solve(eq, sym):
    """Best-effort numeric fallback for equations sympy.solve can't handle in closed
    form (e.g. transcendental ones like x = cos(x)). Tries a spread of starting points
    and keeps the distinct roots nsolve actually converges to, verified by residual."""
    if not isinstance(eq, sympy.Eq):
        return None
    expr = eq.lhs - eq.rhs
    roots = []
    for guess in (-10, -3, -1, -0.5, 0.5, 1, 3, 10):
        try:
            root = sympy.nsolve(expr, sym, guess)
            residual = complex(expr.subs(sym, root))
        except Exception:
            continue
        if abs(residual) > 1e-6:
            continue
        if not any(abs(complex(root) - complex(r)) < 1e-6 for r in roots):
            roots.append(root)
    return roots or None


def do_solve(text, var=None, context=None, funcs=None):
    eq = _parse_equation(text, funcs)
    sym, eq = resolve_working_var(eq, var, context)
    try:
        solutions = sympy.solve(eq, sym)
    except Exception as e:
        numeric = _try_numeric_solve(eq, sym)
        if numeric is None:
            raise AlgebraError(str(e)) from e
        solutions = numeric
    return sym, solutions


def do_solve_system(texts, var_names=None, context=None, funcs=None):
    """Solve a system of simultaneous equations, e.g. ["x+y=3", "x-y=1"].

    Mirrors do_solve's variable-resolution rules but across the whole system at
    once: an explicit list of variable names always wins; otherwise session
    context is folded into every equation first, and whatever free symbols
    remain across the system are the ones solved for.
    """
    eqs = [_parse_equation(t, funcs) for t in texts]
    if var_names:
        syms = [sympy.Symbol(v) for v in var_names]
        eqs = [substitute_context(eq, context, protect=set(var_names)) for eq in eqs]
    else:
        if context:
            eqs = [substitute_context(eq, context) for eq in eqs]
        free = set()
        for eq in eqs:
            free |= eq.free_symbols
        syms = sorted(free, key=lambda s: s.name)
    if not syms:
        raise AlgebraError("no variables to solve for")
    try:
        solutions = sympy.solve(eqs, syms, dict=True)
    except Exception as e:
        raise AlgebraError(str(e)) from e
    return syms, solutions


def do_eval(text, context=None, funcs=None):
    return do_simplify(text, context, funcs)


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
    return _parse_bound_value(text), direction


def do_limit(text, var=None, point=None, direction=None, context=None, funcs=None):
    if not point:
        raise AlgebraError("a limit point is required, e.g. 'as x -> 0' or --point 0")
    expr = _prepare(text, funcs)
    sym, expr = resolve_working_var(expr, var, context)
    pt, point_dir = _parse_limit_point(str(point))
    try:
        return sympy.limit(expr, sym, pt, dir=direction or point_dir or "+-")
    except Exception as e:
        raise AlgebraError(str(e)) from e
