"""Wolfram-Alpha style calculator CLI.

Fast path (fastmath) -> sympy algebra -> OpenRouter LLM fallback, in that order,
for every operation. Supports explicit subcommands (diff/integrate/simplify/solve/plot/eval)
as well as free-form natural-language queries and an interactive REPL.
"""
from __future__ import annotations

import argparse
import re
import sys

import sympy

from . import algebra
from . import fastmath
from . import llm
from . import plot as plotmod

_ERRORS = (algebra.AlgebraError, fastmath.FastMathError, llm.LLMError, plotmod.PlotError)

_ALIASES = {"derivative": "diff", "integral": "integrate", "graph": "plot"}
_KNOWN_COMMANDS = {
    "eval", "diff", "derivative", "integrate", "integral",
    "simplify", "solve", "plot", "graph", "repl",
}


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

    sp = sub.add_parser("simplify", help="simplify an expression")
    sp.add_argument("expr", nargs="+")

    sp = sub.add_parser("solve", help="solve an equation for a variable")
    sp.add_argument("expr", nargs="+")
    sp.add_argument("--var", default=None)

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
        s = sympy.sstr(value)
        print(s)
        if value.is_number:
            try:
                approx = complex(value.evalf())
            except (TypeError, ValueError):
                return
            approx_str = fastmath.format_number(approx.real if abs(approx.imag) < 1e-9 else approx)
            if approx_str != s:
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
    try:
        result = compute()
    except algebra.AlgebraError:
        print(llm.fallback(mode, text if fallback_query is None else fallback_query))
        return
    render(result)


def run_eval(text):
    try:
        print(fastmath.format_number(fastmath.evaluate(text)))
        return
    except fastmath.FastMathError:
        pass
    _try_or_fallback("eval", text, lambda: algebra.do_eval(text))


def run_diff(text, var, order):
    _try_or_fallback(
        "diff", text, lambda: algebra.do_diff(text, var, order),
        fallback_query=_fallback_query(text, var, order),
    )


def run_integrate(text, var):
    _try_or_fallback(
        "integrate", text, lambda: algebra.do_integrate(text, var),
        fallback_query=_fallback_query(text, var),
    )


def run_simplify(text):
    _try_or_fallback("simplify", text, lambda: algebra.do_simplify(text))


def _render_solve(result):
    sym, solutions = result
    # sympy.solve returns a plain list for equalities, but for inequalities (now that
    # relational operators are parsed instead of forced through Eq) it returns a single
    # Relational/And/Or describing the solution set -- not a list of discrete solutions.
    if not isinstance(solutions, (list, tuple)):
        print(f"{sym}: {solutions}")
    elif not solutions:
        print("No solution found.")
    else:
        for sol in solutions:
            print(f"{sym} = {sol}")


def run_solve(text, var):
    _try_or_fallback(
        "solve", text, lambda: algebra.do_solve(text, var),
        render=_render_solve, fallback_query=_fallback_query(text, var),
    )


class _RenderedPlot(Exception):
    """The LLM fallback already produced a full rendered plot (via plot.render_plot)."""

    def __init__(self, text):
        super().__init__(text)
        self.text = text


def _prep_plot_expr(text, allow_full_render):
    try:
        expr = algebra.to_sympy(text)
    except algebra.AlgebraError:
        rewritten = llm.fallback("plot", text)
        try:
            expr = algebra.to_sympy(rewritten)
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


def run_plot(exprs, xmin, xmax, ymin, ymax, width, height):
    functions = []
    for e in exprs:
        try:
            expr, x = _prep_plot_expr(e, allow_full_render=len(exprs) == 1)
        except _RenderedPlot as rendered:
            print(rendered.text)
            return
        functions.append((e, expr, x))
    print(plotmod.render_plot(functions, xmin, xmax, ymin, ymax, width, height))


_VAR_CLAUSE_RE = re.compile(r"\b(?:for|wrt|with respect to)\s+([a-zA-Z]\w*)\s*$", re.I)


def _split_var_clause(s):
    m = _VAR_CLAUSE_RE.search(s)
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


def run_query(text, args):
    text = text.strip()

    m = _PLOT_RE.match(text)
    if m:
        exprs = _split_functions(m.group(1))
        return run_plot(exprs, args.xmin, args.xmax, args.ymin, args.ymax, args.width, args.height)

    m = _DDX_WRAPPED_RE.match(text) or _DDX_BARE_RE.match(text)
    if m:
        return run_diff(m.group(2), m.group(1), 1)

    m = _DIFF_RE.match(text)
    if m:
        expr, var = _split_var_clause(m.group(1))
        return run_diff(expr, var, 1)

    m = _INTEGRATE_RE.match(text)
    if m:
        expr, var = _split_var_clause(m.group(1))
        return run_integrate(expr, var)

    m = _SIMPLIFY_RE.match(text)
    if m:
        return run_simplify(m.group(1))

    m = _SOLVE_RE.match(text)
    if m:
        expr, var = _split_var_clause(m.group(1))
        return run_solve(expr, var)

    if "=" in text and "==" not in text and re.search(r"[a-zA-Z]", text):
        expr, var = _split_var_clause(text)
        return run_solve(expr, var)

    return run_eval(text)


def run_repl(parser):
    print("jodiecalc -- a Wolfram-Alpha style calculator. Type 'exit' or Ctrl-D to quit.")
    default_args = parser.parse_args(["query"])
    while True:
        try:
            line = input(">> ")
        except EOFError:
            print()
            return 0
        line = line.strip()
        if not line:
            continue
        if line.lower() in ("exit", "quit"):
            return 0
        try:
            run_query(line, default_args)
        except _ERRORS as e:
            print(f"error: {e}", file=sys.stderr)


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
            run_integrate(" ".join(args.expr), args.var)
        elif command == "simplify":
            run_simplify(" ".join(args.expr))
        elif command == "solve":
            run_solve(" ".join(args.expr), args.var)
        elif command == "plot":
            run_plot(args.expr, args.xmin, args.xmax, args.ymin, args.ymax, args.width, args.height)
    except _ERRORS as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
