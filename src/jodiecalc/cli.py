"""Wolfram-Alpha style calculator CLI.

Fast path (fastmath) -> sympy algebra -> OpenRouter LLM fallback, in that order,
for every operation. Supports explicit subcommands (diff/integrate/simplify/solve/
limit/convert/plot/eval) as well as free-form natural-language queries and an
interactive REPL with session variables (assignments and `ans`).
"""
from __future__ import annotations

import argparse
import atexit
import os
import re
import sys

import sympy

from . import algebra
from . import fastmath
from . import llm
from . import plot as plotmod
from . import units as unitsmod

try:
    import readline
except ImportError:  # not available on some platforms (e.g. stock Windows Python)
    readline = None

_ERRORS = (algebra.AlgebraError, fastmath.FastMathError, llm.LLMError, plotmod.PlotError, unitsmod.UnitError)
_FALLBACK_TRIGGERS = (algebra.AlgebraError, unitsmod.UnitError)

_ALIASES = {"derivative": "diff", "integral": "integrate", "graph": "plot"}
_KNOWN_COMMANDS = {
    "eval", "diff", "derivative", "integrate", "integral",
    "simplify", "solve", "limit", "convert", "plot", "graph", "repl",
}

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

    sp = sub.add_parser("simplify", help="simplify an expression")
    sp.add_argument("expr", nargs="+")

    sp = sub.add_parser("solve", help="solve an equation, or comma-separated system, for one or more variables")
    sp.add_argument("expr", nargs="+", help="e.g. 'x^2 - 4 = 0' or 'x+y=3, x-y=1'")
    sp.add_argument("--var", default=None, help="variable(s) to solve for, e.g. 'x' or 'x, y'")

    sp = sub.add_parser("limit", help="compute a limit")
    sp.add_argument("expr", nargs="+")
    sp.add_argument("--var", default=None)
    sp.add_argument("--point", default=None, help="the point approached, e.g. 0, oo, -oo")
    sp.add_argument("--dir", dest="direction", choices=["+", "-", "+-"], default=None)

    sp = sub.add_parser("convert", help="convert a quantity between units")
    sp.add_argument("value", help="quantity with its unit, e.g. '5 km' or '60 mph'")
    sp.add_argument("target", help="target unit, e.g. miles, m/s, celsius")

    sp = sub.add_parser("plot", aliases=["graph"], help="plot one or more functions with braille dots")
    sp.add_argument("expr", nargs="+", help="one function per argument, e.g. plot 'sin(x)' 'cos(x)'")
    _add_plot_flags(sp)

    sub.add_parser("repl", help="interactive mode")

    sp = sub.add_parser("query", help=argparse.SUPPRESS)
    sp.add_argument("text", nargs="*")
    _add_plot_flags(sp)

    return p


def print_result(value):
    if isinstance(value, (int, float, complex)):
        print(fastmath.format_number(value))
        return
    if isinstance(value, sympy.Basic):
        print(sympy.pretty(value))
        if value.is_number:
            try:
                approx = complex(value.evalf())
            except (TypeError, ValueError):
                return
            approx_str = fastmath.format_number(approx.real if abs(approx.imag) < 1e-9 else approx)
            if approx_str != sympy.sstr(value):
                print(f"~ {approx_str}")
        return
    print(value)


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


def _try_or_fallback(mode, text, compute, render=print_result, fallback_query=None):
    """Run compute(), rendering and returning its result -- or, if the algebra layer
    can't handle it, fall through to the LLM and return that (already-printed) text.
    The return value lets REPL callers bind ``ans`` to whatever was just produced."""
    try:
        result = compute()
    except _FALLBACK_TRIGGERS:
        text_result = llm.fallback(mode, text if fallback_query is None else fallback_query)
        print(text_result)
        return text_result
    render(result)
    return result


def run_eval(text, context=None, funcs=None):
    if not context and not funcs:
        try:
            value = fastmath.evaluate(text)
            print(fastmath.format_number(value))
            return value
        except fastmath.FastMathError:
            pass
    return _try_or_fallback("eval", text, lambda: algebra.do_eval(text, context=context, funcs=funcs))


def run_diff(text, var, order, context=None, funcs=None):
    return _try_or_fallback(
        "diff", text, lambda: algebra.do_diff(text, var, order, context=context, funcs=funcs),
        fallback_query=_fallback_query(text, var, order),
    )


def run_integrate(text, var, context=None, funcs=None, lower=None, upper=None):
    fallback_query = _fallback_query(text, var)
    if lower is not None:
        fallback_query = f"{fallback_query} from {lower} to {upper}"
    return _try_or_fallback(
        "integrate", text,
        lambda: algebra.do_integrate(text, var, context=context, funcs=funcs, lower=lower, upper=upper),
        fallback_query=fallback_query,
    )


def run_simplify(text, context=None, funcs=None):
    return _try_or_fallback(
        "simplify", text, lambda: algebra.do_simplify(text, context=context, funcs=funcs)
    )


def _render_solve(result):
    sym, solutions = result
    # sympy.solve returns a plain list for equalities, but for inequalities (now that
    # relational operators are parsed instead of forced through Eq) it returns a single
    # Relational/And/Or describing the solution set -- not a list of discrete solutions.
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


def run_solve(text, var, context=None, funcs=None):
    parts = _split_functions(text)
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


_LIMIT_AS_RE = re.compile(r"\bas\s+([a-zA-Z]\w*)\s*(?:->|→|=>|goes\s+to|approaches)\s*(\S+)\s*$", re.I)


def _split_limit_clause(s):
    m = _LIMIT_AS_RE.search(s)
    if m:
        return s[: m.start()].strip(), m.group(1), m.group(2)
    return s.strip(), None, None


def run_limit(text, var, point, direction=None, context=None, funcs=None):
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
_CONVERT_TO_RE = re.compile(r"^(.*?)\s+to\s+(.+)$", re.I)
_CONVERT_IN_RE = re.compile(r"^(.*?)\s+in\s+(.+)$", re.I)
_LEADING_NUMBER_RE = re.compile(r"^\s*[+-]?(?:\d+\.?\d*|\.\d+)")


def _split_convert_text(s):
    m = _CONVERT_TO_RE.match(s) or _CONVERT_IN_RE.match(s)
    if not m:
        return None
    value, target = m.group(1).strip(), m.group(2).strip()
    if not re.search(r"[a-zA-Z]", target):
        # bare numbers on the right (e.g. "1 to 3") aren't a unit conversion
        return None
    return value, target


def run_convert(value_text, target_text):
    def _render(pair):
        value, label = pair
        print(f"{fastmath.format_number(value)} {label}")

    result = _try_or_fallback(
        "convert", f"{value_text} to {target_text}",
        lambda: unitsmod.convert(value_text, target_text),
        render=_render,
    )
    return result[0] if isinstance(result, tuple) else result


class _RenderedPlot(Exception):
    """The LLM fallback already produced a full rendered plot (via plot.render_plot)."""

    def __init__(self, text):
        super().__init__(text)
        self.text = text


def _prep_plot_expr(text, allow_full_render, context=None, funcs=None):
    try:
        expr = algebra.to_sympy(text, funcs)
        expr = algebra.substitute_functions(expr, funcs)
        expr = algebra.substitute_context(expr, context)
    except algebra.AlgebraError:
        rewritten = llm.fallback("plot", text)
        try:
            expr = algebra.to_sympy(rewritten, funcs)
            expr = algebra.substitute_functions(expr, funcs)
            expr = algebra.substitute_context(expr, context)
        except algebra.AlgebraError:
            # Only trust the LLM's "I rendered it myself" escape hatch when this is the
            # only function in the request -- otherwise it silently discards whatever
            # sibling functions already parsed fine (see run_plot below).
            if allow_full_render:
                raise _RenderedPlot(rewritten) from None
            raise algebra.AlgebraError(
                f"{text!r} could not be turned into a plottable single-variable function"
            ) from None
    free = sorted(expr.free_symbols, key=lambda s: s.name)
    if len(free) > 1:
        names = ", ".join(s.name for s in free)
        raise algebra.AlgebraError(
            f"{text!r} has more than one variable ({names}); plotting needs a single-variable function"
        )
    x = sympy.Symbol("x")
    if free and free[0].name != "x":
        expr = expr.subs(free[0], x)
    return expr, x


def run_plot(exprs, xmin, xmax, ymin, ymax, width, height, context=None, funcs=None):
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


def _split_var_clause(s):
    m = _VAR_CLAUSE_RE.search(s)
    if m:
        return s[: m.start()].strip(), m.group(1)
    return s.strip(), None


# Same as _VAR_CLAUSE_RE but for solve, where "for x, y" / "for x and y" naming a
# whole system's unknowns is meaningful (diff/integrate/limit only ever take one).
_MULTI_VAR_CLAUSE_RE = re.compile(
    r"\b(?:for|wrt|with respect to)\s+([a-zA-Z]\w*(?:\s*(?:,|and)\s*[a-zA-Z]\w*)*)\s*$", re.I
)


def _split_solve_var_clause(s):
    m = _MULTI_VAR_CLAUSE_RE.search(s)
    if m:
        return s[: m.start()].strip(), m.group(1)
    return s.strip(), None


def _split_functions(s):
    parts, depth, cur = [], 0, ""
    for tok in re.split(r"(\(|\)|,|\band\b)", s, flags=re.I):
        if tok == "(":
            depth += 1
            cur += tok
        elif tok == ")":
            depth -= 1
            cur += tok
        elif depth == 0 and (tok == "," or tok.lower() == "and"):
            if cur.strip():
                parts.append(cur.strip())
            cur = ""
        else:
            cur += tok
    if cur.strip():
        parts.append(cur.strip())
    return parts or [s.strip()]


_PLOT_RE = re.compile(r"^(?:plot|graph)\b[:\s]*(.*)$", re.I)
# d/dx(expr) with a real wrapping paren pair, vs. bare d/dx expr with no wrapping.
_DDX_WRAPPED_RE = re.compile(r"^d\s*/\s*d([a-zA-Z])\s*\((.*)\)\s*$", re.I)
_DDX_BARE_RE = re.compile(r"^d\s*/\s*d([a-zA-Z])\s+(.*)$", re.I)
_DIFF_RE = re.compile(r"^(?:derivative(?:\s+of)?|differentiate|diff)\b[:\s]*(.*)$", re.I)
_INTEGRATE_RE = re.compile(r"^(?:integrate|integral(?:\s+of)?)\b[:\s]*(.*)$", re.I)
_SIMPLIFY_RE = re.compile(r"^simplify\b[:\s]*(.*)$", re.I)
_SOLVE_RE = re.compile(r"^solve\b[:\s]*(.*)$", re.I)
_LIMIT_RE = re.compile(r"^limit(?:\s+of)?\b[:\s]*(.*)$", re.I)
_INTEGRATE_BOUNDS_RE = re.compile(r"\bfrom\s+(.+?)\s+to\s+(.+?)\s*$", re.I)


def _split_integrate_bounds(s):
    m = _INTEGRATE_BOUNDS_RE.search(s)
    if m:
        return s[: m.start()].strip(), m.group(1).strip(), m.group(2).strip()
    return s.strip(), None, None


def run_query(text, args, context=None, funcs=None):
    text = text.strip()

    m = _PLOT_RE.match(text)
    if m:
        exprs = _split_functions(m.group(1))
        return run_plot(
            exprs, args.xmin, args.xmax, args.ymin, args.ymax, args.width, args.height,
            context=context, funcs=funcs,
        )

    m = _LIMIT_RE.match(text)
    if m:
        expr, var, point = _split_limit_clause(m.group(1))
        return run_limit(expr, var, point, context=context, funcs=funcs)

    m = _DDX_WRAPPED_RE.match(text) or _DDX_BARE_RE.match(text)
    if m:
        return run_diff(m.group(2), m.group(1), 1, context=context, funcs=funcs)

    m = _DIFF_RE.match(text)
    if m:
        expr, var = _split_var_clause(m.group(1))
        return run_diff(expr, var, 1, context=context, funcs=funcs)

    m = _INTEGRATE_RE.match(text)
    if m:
        expr, lower, upper = _split_integrate_bounds(m.group(1))
        expr, var = _split_var_clause(expr)
        return run_integrate(expr, var, context=context, funcs=funcs, lower=lower, upper=upper)

    m = _SIMPLIFY_RE.match(text)
    if m:
        return run_simplify(m.group(1), context=context, funcs=funcs)

    m = _SOLVE_RE.match(text)
    if m:
        expr, var = _split_solve_var_clause(m.group(1))
        return run_solve(expr, var, context=context, funcs=funcs)

    m = _CONVERT_PREFIX_RE.match(text)
    if m:
        split = _split_convert_text(m.group(1))
        if split is None:
            raise algebra.AlgebraError(f"expected '<value> <unit> to <unit>', got {m.group(1)!r}")
        return run_convert(*split)

    if _LEADING_NUMBER_RE.match(text):
        split = _split_convert_text(text)
        if split is not None:
            return run_convert(*split)

    if "=" in text and "==" not in text and re.search(r"[a-zA-Z]", text):
        expr, var = _split_solve_var_clause(text)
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
        # Python >= 3.13: input() no longer auto-records history by default, so we
        # add each line ourselves in run_repl() instead -- make sure it's not doing
        # both and duplicating entries.
        readline.set_auto_history(False)
    atexit.register(readline.write_history_file, _HISTORY_FILE)


_ASSIGN_RE = re.compile(r"^([a-zA-Z_]\w*)\s*=\s*(?!=)(.+)$")
_FUNC_DEF_RE = re.compile(r"^([a-zA-Z_]\w*)\(\s*([a-zA-Z_]\w*(?:\s*,\s*[a-zA-Z_]\w*)*)\s*\)\s*=\s*(?!=)(.+)$")
_BINDABLE = (int, float, complex, sympy.Basic)


def _split_statement_chain(line):
    """A line of nothing but definitions/assignments joined by "," or "and" (e.g.
    "f(x) = x^2, g(x) = x + 1" or "x = 5 and y = 3") is executed as separate
    statements in order. Anything else -- notably `plot sin(x), cos(x)`, which
    already means "two functions to one plot call" -- is left as a single line,
    so this can't collide with commands that use "," internally themselves."""
    parts = _split_functions(line)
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
                mdef = _FUNC_DEF_RE.match(stmt)
                massign = None if mdef else _ASSIGN_RE.match(stmt)
                if mdef:
                    name = mdef.group(1)
                    params = [p.strip() for p in mdef.group(2).split(",")]
                    body = algebra.do_define(mdef.group(3), params, context=state, funcs=funcs)
                    funcs[name] = (params, body)
                    head = sympy.Function(name)(*(sympy.Symbol(p) for p in params))
                    print(sympy.pretty(sympy.Eq(head, body, evaluate=False)))
                    continue
                if massign:
                    name, rhs = massign.group(1), massign.group(2)
                    result = algebra.do_eval(rhs, context=state, funcs=funcs)
                    print_result(result)
                    state[name] = result
                else:
                    result = run_query(stmt, default_args, context=state, funcs=funcs)
                if isinstance(result, _BINDABLE):
                    state["ans"] = result
        except _ERRORS as e:
            print(f"error: {e}", file=sys.stderr)
            continue


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = build_parser()

    if not argv:
        return run_repl(parser)

    if argv[0] not in _KNOWN_COMMANDS and argv[0] not in ("-h", "--help"):
        argv = ["query", *argv]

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
        elif command == "eval":
            run_eval(" ".join(args.expr))
        elif command == "diff":
            run_diff(" ".join(args.expr), args.var, args.order)
        elif command == "integrate":
            run_integrate(" ".join(args.expr), args.var, lower=args.lower, upper=args.upper)
        elif command == "simplify":
            run_simplify(" ".join(args.expr))
        elif command == "solve":
            run_solve(" ".join(args.expr), args.var)
        elif command == "limit":
            run_limit(" ".join(args.expr), args.var, args.point, args.direction)
        elif command == "convert":
            run_convert(args.value, args.target)
        elif command == "plot":
            run_plot(args.expr, args.xmin, args.xmax, args.ymin, args.ymax, args.width, args.height)
    except _ERRORS as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
