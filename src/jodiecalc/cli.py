"""Wolfram-Alpha style calculator CLI.

Fast path (fastmath) -> sympy algebra -> OpenRouter LLM fallback, in that order,
for every operation. Supports explicit subcommands (diff/integrate/simplify/solve/
limit/convert/plot/eval) as well as free-form natural-language queries and an
interactive REPL with session variables (assignments and `ans`).
"""
from __future__ import annotations

import argparse
import atexit
import math
import os
import re
import string
import sys
from typing import NamedTuple

from . import fastmath
from ._lazy import lazy_import
from .errors import (
    AlgebraError, CalcError, FastMathError, InputError, LLMNotConfigured, PlotError, UnitError,
)

try:
    import readline
except ImportError:
    readline = None

# These dominate startup time, so they load on first use. Don't touch their attributes
# at module level: that would trigger the import and undo the saving.
sympy = lazy_import("sympy")
algebra = lazy_import("jodiecalc.algebra")
llm = lazy_import("jodiecalc.llm")
phrases = lazy_import("jodiecalc.phrases")  # light, but compiles a lot of patterns
plotmod = lazy_import("jodiecalc.plot")
unitsmod = lazy_import("jodiecalc.units")

_FALLBACK_TRIGGERS = (AlgebraError, UnitError)

_ALIASES = {"derivative": "diff", "integral": "integrate", "graph": "plot"}
# Commands that take no flags: everything, including clauses like "from 0 to 5", is in the text.
_TEXT_COMMANDS = {
    "simplify": "simplify an expression",
    "factor": "factor a polynomial or an integer, e.g. 'x^2 - 4' or 360",
    "expand": "expand an expression, e.g. '(x+1)^3'",
    "series": "Taylor series, e.g. 'sin(x)' or 'ln(x) at 1 order 4'",
    "sum": "finite or infinite sum, e.g. '1/n^2 from n=1 to oo'",
    "inverse": "inverse of a function, e.g. 'e^(2x)'",
    "newton": "Newton iteration formula, and the root if given a start, e.g. 'x^2 = 2 from 1'",
    "halley": "Halley iteration formula, and the root if given a start, e.g. 'x^2 = 2 from 1'",
    "householder": "Householder iteration formulas for orders 1-5, or one order, e.g. 'x^2 = 2 order 4 from 1'",
}
_KNOWN_COMMANDS = {
    *_TEXT_COMMANDS,
    "eval", "diff", "derivative", "integrate", "integral",
    "solve", "limit", "convert", "plot", "graph", "repl",
}

# The rest go through run_query, which interprets the text itself.
_EXPR_COMMANDS = {"eval", "diff", "integrate", "solve", "limit"}

_HISTORY_FILE = os.path.expanduser("~/.jodiecalc_history")


def _add_plot_flags(sp):
    sp.add_argument("-w", "--width", type=int, default=None, help="plot width in characters")
    sp.add_argument("--height", type=int, default=None, help="plot height in characters")
    sp.add_argument("--xmin", type=float, default=-10.0)
    sp.add_argument("--xmax", type=float, default=10.0)
    sp.add_argument("--ymin", type=float, default=None)
    sp.add_argument("--ymax", type=float, default=None)


def build_parser():
    p = argparse.ArgumentParser(prog="calc", description="A Wolfram-Alpha style calculator CLI.")
    sub = p.add_subparsers(dest="command")

    sp = sub.add_parser("eval", help="evaluate an expression")
    sp.add_argument("expr", nargs="+")

    sp = sub.add_parser("diff", aliases=["derivative"], help="differentiate an expression")
    sp.add_argument("expr", nargs="+")
    sp.add_argument("--var", default=None)
    sp.add_argument("--order", type=int, default=1)

    sp = sub.add_parser("integrate", aliases=["integral"], help="integrate an expression")
    sp.add_argument("expr", nargs="+")
    sp.add_argument("--var", default=None)
    sp.add_argument("--lower", default=None, help="lower bound, for a definite integral")
    sp.add_argument("--upper", default=None, help="upper bound, for a definite integral")

    sp = sub.add_parser("solve", help="solve an equation, or comma-separated system, for one or more variables")
    sp.add_argument("expr", nargs="+", help="e.g. 'x^2 - 4 = 0' or 'x+y=3, x-y=1'")
    sp.add_argument("--var", default=None, help="variable(s) to solve for, e.g. 'x' or 'x, y'")

    sp = sub.add_parser("limit", help="compute a limit")
    sp.add_argument("expr", nargs="+")
    sp.add_argument("--var", default=None)
    sp.add_argument("--point", default=None, help="the point approached, e.g. 0, oo, -oo")
    sp.add_argument("--dir", dest="direction", choices=["+", "-", "+-"], default=None)

    sp = sub.add_parser("convert", help="convert a quantity between units")
    sp.add_argument("quantity", nargs="+",
                    help="quantity and target unit, e.g. '5 km' miles, or 180 cm to feet and inches")

    sp = sub.add_parser("plot", aliases=["graph"], help="plot one or more functions with braille dots")
    sp.add_argument("expr", nargs="+", help="one function per argument, then an optional range, e.g. plot 'sin(x)' 'cos(x)' from 0 to 2pi")
    _add_plot_flags(sp)

    for name, help_text in _TEXT_COMMANDS.items():
        sub.add_parser(name, help=help_text).add_argument("expr", nargs="+")

    sub.add_parser("repl", help="interactive mode")

    sp = sub.add_parser("query", help=argparse.SUPPRESS)
    sp.add_argument("text", nargs="*")
    _add_plot_flags(sp)

    return p


def print_result(value):
    if isinstance(value, (int, float, complex)):
        print(fastmath.format_number(value))
        return
    if isinstance(value, sympy.Float):
        print(value)  # pretty() would wrap long ones
        return
    if isinstance(value, sympy.Basic):
        print(sympy.pretty(value))
        if value.is_number and not value.is_Integer:
            try:
                approx = complex(value.evalf())
            except (TypeError, ValueError):
                return
            approx_str = fastmath.format_number(approx.real if abs(approx.imag) < 1e-9 else approx)
            if approx_str != sympy.sstr(value):
                print(f"~ {approx_str}")
        return
    print(value)


def _render_maybe_numeric(value):
    if isinstance(value, sympy.Float):
        print(f"~ {fastmath.format_number(float(value))}")
    else:
        print_result(value)


def _fallback_query(text, var=None, order=None):
    """Fold a --var/--order hint into the text sent to the LLM fallback, so a
    hint that was too much for the algebra layer isn't silently lost on the
    way to the LLM."""
    extra = []
    if var:
        extra.append(f"with respect to {var}")
    if order and order != 1:
        extra.append(f"(order {order})")
    return f"{text} {' '.join(extra)}" if extra else text


def _ask_llm(mode, query, error):
    """The LLM's answer, or ``error`` -- which says what was wrong -- if it isn't set up."""
    try:
        return llm.fallback(mode, query)
    except LLMNotConfigured:
        raise type(error)(f"{error}\n(set OPENROUTER_API_KEY to have an LLM try queries like this)") from None


def _try_or_fallback(mode, text, compute, render=print_result, fallback_query=None, to_ans=lambda r: r):
    """Run compute(), rendering and returning its result -- or, if the algebra layer
    can't handle it, fall through to the LLM and return that (already-printed) text.
    The return value lets REPL callers bind ``ans`` to whatever was just produced;
    ``to_ans`` picks that out of a computed result that isn't itself a plain value."""
    try:
        result = compute()
    except _FALLBACK_TRIGGERS as e:
        text_result = _ask_llm(mode, fallback_query or text, e)
        print(text_result)
        return text_result
    render(result)
    return to_ans(result)


class _Quantity(NamedTuple):
    forms: list  # [(value, unit), ...], the same quantity in each


def run_eval(text, context=None, funcs=None):
    if not context and not funcs:
        try:
            value = fastmath.evaluate(text)
            print(fastmath.format_number(value))
            return value
        except FastMathError:
            pass
    is_quantity = phrases.looks_like_quantity(text)

    def compute():
        if is_quantity:
            try:
                return _Quantity(unitsmod.evaluate(text))
            except UnitError:
                pass
        try:
            return algebra.do_eval(phrases.degrees_to_radians(text), context=context, funcs=funcs)
        except AlgebraError as e:
            # Words that aren't maths may be units: "5 furlongs", "speed of light".
            try:
                return _Quantity(unitsmod.evaluate(text))
            except UnitError as unit_error:
                raise (unit_error if is_quantity else e) from None

    def render(result):
        if isinstance(result, _Quantity):
            for prefix, (value, label) in zip(("", "= "), result.forms):
                print(f"{prefix}{fastmath.format_number(value)} {label}".rstrip())
        else:
            print_result(result)

    return _try_or_fallback(
        "eval", text, compute, render=render,
        to_ans=lambda result: result.forms[0][0] if isinstance(result, _Quantity) else result,
    )


_BASE_RE = re.compile(
    r"^(?:convert\s+)?(.+?)\s+(?:in|to|into|as)\s+(?:(hex(?:adecimal)?|bin(?:ary)?|oct(?:al)?|dec(?:imal)?)|base\s+(\d+))$",
    re.I,
)
_BASE_FORMATS = {"h": "#x", "b": "#b", "o": "#o", "d": "d"}


def run_base(text, name=None, base=None, context=None, funcs=None):
    """Write an integer in hex, binary, octal or any base up to 36."""
    digits = string.digits + string.ascii_lowercase
    if base is not None and not 2 <= base <= len(digits):
        raise InputError(f"base must be between 2 and {len(digits)}")
    value = algebra.prepare_expr(text, context=context, funcs=funcs)
    if name and name[0].lower() == "d" and value.is_number and not value.is_Integer:
        return run_eval(f"N({text})", context=context, funcs=funcs)
    if not value.is_Integer:
        raise InputError(f"only whole numbers can be written in another base, got {text!r}")
    if name:
        print(format(int(value), _BASE_FORMATS[name[0].lower()]))
    else:
        _, *places = sympy.ntheory.digits(abs(int(value)), base)
        print(f"{'-' if value < 0 else ''}{''.join(digits[d] for d in places)} (base {base})")
    return value


def run_diff(text, var=None, order=1, context=None, funcs=None):
    return _try_or_fallback(
        "diff", text, lambda: algebra.do_diff(text, var, order, context=context, funcs=funcs),
        fallback_query=_fallback_query(text, var, order),
    )


_DIFFERENTIAL_RE = re.compile(r"(?:(?<=[\s\d)])|(?<=\*))d([a-zA-Z])\s*$")


def run_integrate(text, var=None, context=None, funcs=None, lower=None, upper=None):
    if lower is None and upper is None:
        text, range_var, bounds = _split_range(text)
        text, clause_var = _split_var_clause(text)
        var = var or clause_var or range_var
        lower, upper = bounds or (None, None)
    if m := _DIFFERENTIAL_RE.search(text):  # the dx of "x^2 dx"
        text, var = text[: m.start()].rstrip(" *") or "1", var or m.group(1)
    fallback_query = _fallback_query(text, var)
    if lower is not None:
        fallback_query = f"{fallback_query} from {lower} to {upper}"
    return _try_or_fallback(
        "integrate", text,
        lambda: algebra.do_integrate(text, var, context=context, funcs=funcs, lower=lower, upper=upper),
        render=_render_maybe_numeric, fallback_query=fallback_query,
    )


def run_simplify(text, context=None, funcs=None):
    return _try_or_fallback(
        "simplify", text, lambda: algebra.do_simplify(text, context=context, funcs=funcs)
    )


def run_factor(text, context=None, funcs=None):
    return _try_or_fallback(
        "factor", text, lambda: algebra.do_factor(text, context=context, funcs=funcs),
        render=lambda value: print(sympy.pretty(value)),
    )


def run_expand(text, context=None, funcs=None):
    return _try_or_fallback("expand", text, lambda: algebra.do_expand(text, context=context, funcs=funcs))


def run_series(text, point="0", order=5, context=None, funcs=None):
    return _try_or_fallback(
        "series", text, lambda: algebra.do_series(text, point, order, context=context, funcs=funcs),
        fallback_query=f"{text} around {point} to order {order}",
        # Show the O(...) term, but leave it out of `ans` so that can be evaluated or plotted.
        to_ans=lambda series: series.removeO(),
    )


def run_sum(text, var, lower, upper, context=None, funcs=None):
    return _try_or_fallback(
        "sum", text, lambda: algebra.do_sum(text, lower, upper, var, context=context, funcs=funcs),
        render=_render_maybe_numeric,
        fallback_query=f"{text} from {f'{var}=' if var else ''}{lower} to {upper}",
    )


def run_inverse(text, context=None, funcs=None):
    def _render(result):
        sym, branches = result
        for branch in branches:
            print(sympy.pretty(sympy.Eq(sympy.Symbol(f"f⁻¹({sym})"), branch, evaluate=False)))

    def _to_ans(result):
        _, branches = result
        return branches[0] if len(branches) == 1 else None

    return _try_or_fallback(
        "inverse", text, lambda: algebra.do_inverse(text, context=context, funcs=funcs),
        render=_render, to_ans=_to_ans,
    )


def _render_householder(result):
    sym = result.sym
    for n, derivative in enumerate(result.derivatives, 1):
        primes = "'" * n if n <= 3 else f"⁽{'⁰¹²³⁴⁵⁶⁷⁸⁹'[n]}⁾"
        print(sympy.pretty(sympy.Eq(sympy.Symbol(f"f{primes}({sym})"), derivative, evaluate=False)))
    for method in result.methods:
        print()
        if len(result.methods) > 1:
            name = {1: " (Newton)", 2: " (Halley)"}.get(method.order, "")
            print(f"order {method.order}{name}:")
        if method.step is None:
            print("undefined for this function")
            continue
        step = method.step.subs(sym, sympy.Symbol(f"{sym}ₙ"))
        print(sympy.pretty(sympy.Eq(sympy.Symbol(f"{sym}ₙ₊₁"), step, evaluate=False)))
        if method.iteration:
            iterates, converged = method.iteration
            start, last = (fastmath.format_number(complex(v), digits=15) for v in (iterates[0], iterates[-1]))
            print(f"~ {last}  ({len(iterates) - 1} steps from {start})" if converged
                  else f"did not converge from {start}")


def run_householder(text, orders, start=None, context=None, funcs=None):
    def _to_ans(result):
        if len(result.methods) > 1:
            return None
        iteration = result.methods[0].iteration
        return sympy.sympify(iteration.iterates[-1]) if iteration and iteration.converged else None

    return _try_or_fallback(
        "householder", text,
        lambda: algebra.do_householder(text, orders, start, context=context, funcs=funcs),
        render=_render_householder, to_ans=_to_ans,
        fallback_query=f"iteration formula for a root of {text} by Householder's method of order "
                       + ", ".join(map(str, orders)) + (f", starting from {start}" if start else ""),
    )


def _render_solve(result):
    sym, solutions = result
    if not isinstance(solutions, (list, tuple)):
        print(sympy.pretty(solutions) if isinstance(solutions, sympy.Basic) else f"{sym}: {solutions}")
    elif not solutions:
        print("No solution found.")
    else:
        for sol in solutions:
            print(sympy.pretty(sympy.Eq(sym, sol)) if isinstance(sol, sympy.Basic) else f"{sym} = {sol}")


def _render_solve_system(result):
    syms, solutions = result
    if not solutions:
        print("No solution found.")
        return
    multi = len(solutions) > 1
    for i, sol in enumerate(solutions):
        if multi:
            print(f"Solution {i + 1}:")
        for sym in syms:
            print(sympy.pretty(sympy.Eq(sym, sol.get(sym, sym))))


_VAR_NAME_SPLIT_RE = re.compile(r"\s*,\s*|\s+and\s+|\s+", re.I)


def _parse_var_names(var):
    if not var:
        return None
    return [v for v in _VAR_NAME_SPLIT_RE.split(var.strip()) if v]


def run_solve(text, var=None, context=None, funcs=None):
    parts = _split_top_level(text)
    if len(parts) > 1:
        return _try_or_fallback(
            "solve", text,
            lambda: algebra.do_solve_system(parts, _parse_var_names(var), context=context, funcs=funcs),
            render=_render_solve_system,
            fallback_query=f"{text} for {var}" if var else text,
        )
    return _try_or_fallback(
        "solve", text, lambda: algebra.do_solve(text, var, context=context, funcs=funcs),
        render=_render_solve, fallback_query=_fallback_query(text, var),
    )


_LIMIT_PREFIX_RE = re.compile(
    r"^(?:as\s+)?([a-zA-Z]\w*)\s*(?:->|→|=>|goes\s+to|approaches)\s*([^\s,]+)\s*,?\s*(?:of\s+)?(.+)$", re.I
)
_LIMIT_AS_RE = re.compile(r"\bas\s+([a-zA-Z]\w*)\s*(?:->|→|=>|goes\s+to|approaches)\s*(\S+)\s*$", re.I)


def _split_limit_clause(s):
    if m := _LIMIT_AS_RE.search(s):
        return s[: m.start()].strip(" ,"), m.group(1), m.group(2)
    if m := _LIMIT_PREFIX_RE.match(s.strip()):
        return m.group(3), m.group(1), m.group(2)
    return s.strip(), None, None


def run_limit(text, var=None, point=None, direction=None, context=None, funcs=None):
    if point is None:
        text, clause_var, point = _split_limit_clause(text)
        var = var or clause_var
    fallback_query = f"{text} as {var or 'x'} -> {point}" if point is not None else text
    return _try_or_fallback(
        "limit", text,
        lambda: algebra.do_limit(text, var, point, direction, context=context, funcs=funcs),
        fallback_query=fallback_query,
    )


_CONVERT_PREFIX_RE = re.compile(r"^convert\b[:\s]*(.*)$", re.I)
# "to" is tried before "in", which may be inches: 5 ft 3 in to cm.
_CONVERT_TARGET_RES = tuple(
    re.compile(rf"^(.+)\s*{separator}\s*(?!per\b)(?=[^\W\d]|°)(.+)$", re.I)
    for separator in (r"(?:\s(?:in)?to\s|->|→|=>)", r"\s(?:in|as)\s")
)


def _split_convert_text(s):
    for pattern in _CONVERT_TARGET_RES:
        if m := pattern.match(s):
            return m.group(1).strip(), m.group(2).strip()
    return None


def run_convert(value_text, target_text):
    def _compute():
        targets = unitsmod.split_mixed_target(target_text)
        if len(targets) > 1:
            return unitsmod.convert_mixed(value_text, targets)
        return [unitsmod.convert(value_text, target_text)]

    def _render(parts):
        print(" ".join(f"{fastmath.format_number(value)} {label}" for value, label in parts))

    return _try_or_fallback(
        "convert", f"{value_text} to {target_text}", _compute, render=_render,
        # An answer in several units isn't one number.
        to_ans=lambda parts: parts[0][0] if len(parts) == 1 else None,
    )


class _RenderedPlot(Exception):
    """The LLM fallback already produced a full rendered plot (via plot.render_plot)."""

    def __init__(self, text):
        super().__init__(text)
        self.text = text


def _prep_plot_expr(text, allow_full_render, context=None, funcs=None):
    try:
        expr = algebra.prepare_expr(text, context=context, funcs=funcs)
    except AlgebraError as e:
        rewritten = _ask_llm("plot", text, e)
        try:
            expr = algebra.prepare_expr(rewritten, context=context, funcs=funcs)
        except AlgebraError:
            if allow_full_render:
                raise _RenderedPlot(rewritten) from None
            raise AlgebraError(
                f"{text!r} could not be turned into a plottable single-variable function"
            ) from None
    free = sorted(expr.free_symbols, key=lambda s: s.name)
    if len(free) > 1:
        names = ", ".join(s.name for s in free)
        raise AlgebraError(
            f"{text!r} has more than one variable ({names}); plotting needs a single-variable function"
        )
    x = sympy.Symbol("x")
    if free and free[0].name != "x":
        expr = expr.subs(free[0], x)
    return expr, x


def run_plot(exprs, xmin, xmax, ymin, ymax, width, height, context=None, funcs=None):
    if not context and not funcs:
        try:
            fast = [(e, fastmath.function_of_x(e)) for e in exprs]
            print(plotmod.render_functions(fast, xmin, xmax, ymin, ymax, width, height))
            return None
        except (FastMathError, PlotError):
            pass  # sympy understands more, and reports any genuine error itself
    functions = []
    for e in exprs:
        try:
            expr, x = _prep_plot_expr(e, allow_full_render=len(exprs) == 1, context=context, funcs=funcs)
        except _RenderedPlot as rendered:
            print(rendered.text)
            return None
        functions.append((e, expr, x))
    print(plotmod.render_plot(functions, xmin, xmax, ymin, ymax, width, height))
    return None


_VAR_CLAUSE_RE = re.compile(r"\b(?:for|wrt|with respect to)\s+([a-zA-Z]\w*)\s*$", re.I)
_MULTI_VAR_CLAUSE_RE = re.compile(
    r"\b(?:for|wrt|with respect to)\s+([a-zA-Z]\w*(?:\s*(?:,|and)\s*[a-zA-Z]\w*)*)\s*$", re.I
)


def _split_var_clause(s, multi=False):
    pat = _MULTI_VAR_CLAUSE_RE if multi else _VAR_CLAUSE_RE
    m = pat.search(s)
    return (s[: m.start()].strip(), m.group(1)) if m else (s.strip(), None)


def _split_top_level(s):
    parts, depth, cur = [], 0, ""
    for tok in re.split(r"(\(|\)|,|\band\b)", s, flags=re.I):
        if depth == 0 and tok.lower() in (",", "and"):
            if cur.strip():
                parts.append(cur.strip())
            cur = ""
        else:
            depth += (tok == "(") - (tok == ")")
            cur += tok
    if cur.strip():
        parts.append(cur.strip())
    return parts or [s.strip()]


_PLOT_RE = re.compile(r"^(?:plot|graph)\b[:\s]*(.*)$", re.I)
_DDX_WRAPPED_RE = re.compile(r"^d\s*/\s*d([a-zA-Z])\s*\((.*)\)\s*$", re.I)
_DDX_BARE_RE = re.compile(r"^d\s*/\s*d([a-zA-Z])\s+(.*)$", re.I)
_D2DX2_RE = re.compile(r"^d\s*\^?\s*(\d+)\s*/\s*d([a-zA-Z])\s*\^?\s*\1\s+(.*)$|^d\s*\^\s*(\d+)\s*/\s*d([a-zA-Z])\s*\^\s*\4\s*\((.*)\)$", re.I)
_NTH_DERIVATIVE_RE = re.compile(
    r"^(first|second|third|fourth|fifth|\d+(?:st|nd|rd|th))\s+derivative(?:\s+of)?\s+(.*)$", re.I
)
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
_DIFF_RE = re.compile(r"^(?:derivative(?:\s+of)?|differentiate|diff)\b[:\s]*(.*)$", re.I)
_INTEGRATE_RE = re.compile(r"^(?:integrate|(?:anti-?derivative|(?:in)?definite\s+integral|integral)(?:\s+of)?)\b[:\s]*(.*)$", re.I)
_SIMPLIFY_RE = re.compile(r"^simplify\b[:\s]*(.*)$", re.I)
_SOLVE_RE = re.compile(r"^solve\b[:\s]*(.*)$", re.I)
_LIMIT_RE = re.compile(r"^lim(?:it)?(?:\s+of)?\b[:\s]*(.*)$", re.I)
_FACTOR_RE = re.compile(r"^factor(?:i[sz]e)?\b[:\s]*(.*)$", re.I)
_EXPAND_RE = re.compile(r"^expand\b[:\s]*(.*)$", re.I)
_SERIES_RE = re.compile(r"^(?:taylor\s+series|taylor|series)(?:\s+(?:of|for))?\b[:\s]*(.*)$", re.I)
_SUM_RE = re.compile(r"^sum(?:\s+of)?\b[:\s]*(.*)$", re.I)
_INVERSE_RE = re.compile(r"^inverse(?:\s+of)?\b[:\s]*(.*)$", re.I)
_HOUSEHOLDER_RE = re.compile(
    r"^(newton|halley|householder)(?:'?s)?(?:\s+(?:method|iterations?))?(?:\s+(?:of|for|on))?\b[:\s]*(.*)$", re.I
)
_HOUSEHOLDER_ORDERS = {"newton": (1,), "halley": (2,), "householder": (1, 2, 3, 4, 5)}

_RANGE_RE = re.compile(
    r"(?:\bfor\s+([a-zA-Z]\w*)\s+)?\bfrom\s+(?:([a-zA-Z]\w*)\s*=\s*)?(.+?)\s+to\s+(.+?)\s*$", re.I
)
_ORDER_RE = re.compile(r"\s*\b(?:(?:up\s+)?to\s+|of\s+|with\s+)?(?:order|degree)\s+(\d+)\b", re.I)
_POINT_RE = re.compile(
    r"\b(?:starting\s+)?(?:from|at|about|around|near)\s+(?:[a-zA-Z]\w*\s*=\s*)?(.+?)\s*$", re.I
)


def _split_range(s):
    """Split "EXPR [for VAR] from [VAR=]A to B" into (EXPR, VAR or None, (A, B) or None)."""
    m = _RANGE_RE.search(s)
    if not m:
        return s.strip(), None, None
    return s[: m.start()].strip(), m.group(1) or m.group(2), (m.group(3), m.group(4))


def _split_order(s, default):
    m = _ORDER_RE.search(s)
    return (f"{s[: m.start()]} {s[m.end():]}".strip(), int(m.group(1))) if m else (s.strip(), default)


def _split_point(s, default):
    m = _POINT_RE.search(s)
    return (s[: m.start()].strip(), m.group(1)) if m else (s.strip(), default)


def _plot_bound(text, context=None, funcs=None):
    try:
        value = fastmath.evaluate(text)
    except FastMathError:
        value = algebra.prepare_expr(text, context=context, funcs=funcs)
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        value = math.nan
    if not math.isfinite(value):
        raise InputError(f"plot range must use finite numbers, got {text!r}")
    return value


def _run_plot_text(text, args, context=None, funcs=None):
    text, _, bounds = _split_range(text)
    xmin, xmax = (_plot_bound(b, context, funcs) for b in bounds) if bounds else (args.xmin, args.xmax)
    return run_plot(
        _split_top_level(text), xmin, xmax, args.ymin, args.ymax, args.width, args.height,
        context=context, funcs=funcs,
    )


_PLAIN_ARITHMETIC_RE = re.compile(r"[\d\s.+\-*/^()]+")


def _interpret(text):
    """Translate English phrasing into notation, saying so when that took any guessing."""
    if _PLAIN_ARITHMETIC_RE.fullmatch(text) and text.count("(") == text.count(")"):
        return text.strip()
    cleaned = phrases.clean(text)
    rewritten = phrases.rewrite(cleaned)
    if rewritten != cleaned:
        print(f"interpreting as: {rewritten}", file=sys.stderr)
    return rewritten


def run_query(text, args, context=None, funcs=None):
    text = _interpret(text)

    if m := _PLOT_RE.match(text):
        return _run_plot_text(m.group(1), args, context=context, funcs=funcs)

    if m := _LIMIT_RE.match(text):
        expr, var, point = _split_limit_clause(m.group(1))
        return run_limit(expr, var, point, context=context, funcs=funcs)

    if m := (_DDX_WRAPPED_RE.match(text) or _DDX_BARE_RE.match(text)):
        return run_diff(m.group(2), m.group(1), context=context, funcs=funcs)

    if m := _D2DX2_RE.match(text):
        order, var, expr = (g for g in m.groups() if g is not None)
        return run_diff(expr, var, int(order), context=context, funcs=funcs)

    if m := _NTH_DERIVATIVE_RE.match(text):
        expr, var = _split_var_clause(m.group(2))
        nth = m.group(1).lower()
        return run_diff(expr, var, _ORDINALS.get(nth) or int(nth[:-2]), context=context, funcs=funcs)

    if m := _DIFF_RE.match(text):
        expr, var = _split_var_clause(m.group(1))
        return run_diff(expr, var, context=context, funcs=funcs)

    if m := _INTEGRATE_RE.match(text):
        return run_integrate(m.group(1), context=context, funcs=funcs)

    if m := _SIMPLIFY_RE.match(text):
        return run_simplify(m.group(1), context=context, funcs=funcs)

    if m := _FACTOR_RE.match(text):
        return run_factor(m.group(1), context=context, funcs=funcs)

    if m := _EXPAND_RE.match(text):
        return run_expand(m.group(1), context=context, funcs=funcs)

    if m := _SERIES_RE.match(text):
        expr, order = _split_order(m.group(1), default=5)
        expr, point = _split_point(expr, default="0")
        return run_series(expr, point, order, context=context, funcs=funcs)

    if m := _SUM_RE.match(text):
        expr, var, bounds = _split_range(m.group(1))
        if bounds is None:
            raise InputError("a sum needs a range, e.g. 'sum k^2 from k=1 to 10'")
        return run_sum(expr, var, *bounds, context=context, funcs=funcs)

    if m := _INVERSE_RE.match(text):
        return run_inverse(m.group(1), context=context, funcs=funcs)

    if m := _HOUSEHOLDER_RE.match(text):
        expr, order = _split_order(m.group(2), default=None)
        orders = _HOUSEHOLDER_ORDERS[m.group(1).lower()] if order is None else (order,)
        expr, start = _split_point(expr, default=None)
        return run_householder(expr, orders, start, context=context, funcs=funcs)

    if m := _SOLVE_RE.match(text):
        expr, var = _split_var_clause(m.group(1), multi=True)
        return run_solve(expr, var, context=context, funcs=funcs)

    if m := _BASE_RE.match(text):
        base = m.group(3) and int(m.group(3))
        return run_base(m.group(1), m.group(2), base, context=context, funcs=funcs)

    if m := _CONVERT_PREFIX_RE.match(text):
        if split := _split_convert_text(m.group(1)):
            return run_convert(*split)
        raise InputError(f"expected '<value> <unit> to <unit>', got {m.group(1)!r}")

    # Without a number up front ("speed of light in mph") it isn't certain to be a conversion,
    # but nothing else would understand the "to" or "in" either.
    if "=" not in text.replace("=>", "") and (split := _split_convert_text(text)):
        return run_convert(*split)

    if "=" in text and "==" not in text and re.search(r"[a-zA-Z]", text):
        expr, var = _split_var_clause(text, multi=True)
        return run_solve(expr, var, context=context, funcs=funcs)

    return run_eval(text, context=context, funcs=funcs)


def _setup_history():
    if readline is None:
        return
    try:
        readline.read_history_file(_HISTORY_FILE)
    except OSError:
        pass
    readline.set_history_length(1000)
    if hasattr(readline, "set_auto_history"):
        readline.set_auto_history(False)
    atexit.register(readline.write_history_file, _HISTORY_FILE)


_ASSIGN_RE = re.compile(r"^([a-zA-Z_]\w*)\s*=\s*(?!=)(.+)$")
_FUNC_DEF_RE = re.compile(r"^([a-zA-Z_]\w*)\(\s*([a-zA-Z_]\w*(?:\s*,\s*[a-zA-Z_]\w*)*)\s*\)\s*=\s*(?!=)(.+)$")


def _is_bindable(value):
    # Plain arithmetic gives a number and plots give None, neither of which should load sympy.
    if value is None:
        return False
    return isinstance(value, (int, float, complex)) or isinstance(value, sympy.Basic)


def _split_statement_chain(line):
    """A line of nothing but definitions/assignments joined by "," or "and" (e.g.
    "f(x) = x^2, g(x) = x + 1" or "x = 5 and y = 3") is executed as separate
    statements in order. Anything else -- notably `plot sin(x), cos(x)`, which
    already means "two functions to one plot call" -- is left as a single line,
    so this can't collide with commands that use "," internally themselves."""
    parts = _split_top_level(line)
    if len(parts) > 1 and all(_ASSIGN_RE.match(p) or _FUNC_DEF_RE.match(p) for p in parts):
        return parts
    return [line]


def run_repl(parser):
    print("jodiecalc -- a Wolfram-Alpha style calculator. Type 'exit' or Ctrl-D to quit.")
    print("Assign variables (x = 5) or define functions (f(x) = x^2 + 1), chaining several")
    print("with ',' or 'and'; reuse them and the last result (ans) in later lines.")
    _setup_history()
    default_args = parser.parse_args(["query"])
    state = {}
    funcs = {}
    while True:
        try:
            line = input(">> ")
        except EOFError:
            print()
            return 0
        line = line.strip()
        if not line:
            continue
        if readline is not None:
            readline.add_history(line)
        if line.lower() in ("exit", "quit"):
            return 0

        try:
            for stmt in _split_statement_chain(line):
                stmt = stmt.strip()
                if mdef := _FUNC_DEF_RE.match(stmt):
                    name, params_str, body_str = mdef.groups()
                    params = [p.strip() for p in params_str.split(",")]
                    body = algebra.do_define(_interpret(body_str), params, context=state, funcs=funcs)
                    funcs[name] = (params, body)
                    head = sympy.Function(name)(*(sympy.Symbol(p) for p in params))
                    print(sympy.pretty(sympy.Eq(head, body, evaluate=False)))
                    continue
                if massign := _ASSIGN_RE.match(stmt):
                    name, rhs = massign.groups()
                    if phrases.looks_like_quantity(rhs):
                        raise InputError(f"variables can't hold units; {rhs!r} has one")
                    result = algebra.do_eval(_interpret(rhs), context=state, funcs=funcs)
                    print_result(result)
                    state[name] = result
                else:
                    result = run_query(stmt, default_args, context=state, funcs=funcs)
                if _is_bindable(result):
                    state["ans"] = result
        except CalcError as e:
            print(f"error: {e}", file=sys.stderr)
            continue


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = build_parser()

    if not argv:
        return run_repl(parser)

    if argv[0] not in _KNOWN_COMMANDS and argv[0] not in ("-h", "--help"):
        # Without the "--", argparse would take a leading minus, as in -x^2, for a flag.
        negative = re.match(r"-(?!-|h$|w(?:\d|$))", argv[0])
        argv = ["query", "--", *argv] if negative else ["query", *argv]

    args = parser.parse_args(argv)
    command = _ALIASES.get(args.command, args.command)

    try:
        if command == "repl":
            return run_repl(parser)
        if command == "query":
            text = " ".join(args.text).strip()
            if not text:
                return run_repl(parser)
            run_query(text, args)
        else:
            expr = _interpret(" ".join(args.expr)) if command in _EXPR_COMMANDS else ""
        if command == "eval":
            run_eval(expr)
        elif command == "diff":
            run_diff(expr, args.var, args.order)
        elif command in _TEXT_COMMANDS:
            run_query(f"{command} {' '.join(args.expr)}", args)
        elif command == "integrate":
            run_integrate(expr, args.var, lower=args.lower, upper=args.upper)
        elif command == "solve":
            run_solve(expr, args.var)
        elif command == "limit":
            run_limit(expr, args.var, args.point, args.direction)
        elif command == "convert":
            if len(args.quantity) == 2:
                run_convert(*map(phrases.clean, args.quantity))
            else:
                run_query(" ".join(["convert", *args.quantity]), args)
        elif command == "plot":
            # Arguments are separate functions, except that an unquoted range spans several.
            split = args.expr.index("from") if "from" in args.expr else len(args.expr)
            _run_plot_text(" ".join([", ".join(args.expr[:split]), *args.expr[split:]]), args)
    except CalcError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
