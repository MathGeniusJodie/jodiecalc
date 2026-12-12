"""Sympy-backed algebra: parsing, simplify, diff, integrate, solve."""
from __future__ import annotations

import difflib
import keyword
import re
import statistics
import unicodedata
from contextlib import contextmanager
from typing import NamedTuple

import mpmath
import sympy
from sympy.core.random import verify_numerically
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from .fastmath import FUNCTION_NAMES
from .errors import AlgebraError, CalcError, InputError

__all__ = [
    "AlgebraError", "to_sympy", "resolve_var", "substitute_context", "substitute_functions",
    "resolve_working_var", "prepare_expr", "do_simplify", "do_diff", "do_integrate", "do_solve",
    "do_solve_system", "do_eval", "do_limit", "do_define", "do_factor", "do_expand", "do_series",
    "do_sum", "do_inverse", "do_householder", "Householder",
    "HouseholderMethod", "Iteration",
]

# convert_xor goes first so that sin^2(x) is recognised as a power of a function.
_TRANSFORMATIONS = standard_transformations + (convert_xor, implicit_multiplication_application)


def _variance(*xs):
    mean = sympy.Add(*xs) / len(xs)
    return sympy.Add(*((x - mean) ** 2 for x in xs)) / (len(xs) - 1)


_LOCAL_DICT = {
    "ans": sympy.Symbol("ans"),  # or it would be split into a*n*s
    "ln": sympy.log, "e": sympy.E, "i": sympy.I, "inf": sympy.oo, "infinity": sympy.oo,
    "arcsin": sympy.asin, "arccos": sympy.acos, "arctan": sympy.atan,
    "ceil": sympy.ceiling, "mod": sympy.Mod,
    "log2": lambda x: sympy.log(x, 2), "log10": lambda x: sympy.log(x, 10),
    "degrees": sympy.deg, "radians": sympy.rad, "hypot": lambda a, b: sympy.sqrt(a**2 + b**2),
    # sympy's own take only two values.
    "gcd": lambda *xs: sympy.gcd(xs), "lcm": lambda *xs: sympy.lcm(xs),
    # Not the statistics module: these stay exact, and work with symbols.
    "mean": lambda *xs: sympy.Add(*xs) / len(xs), "median": lambda *xs: statistics.median(xs),
    "variance": _variance, "stdev": lambda *xs: sympy.sqrt(_variance(*xs)),
}


def _build_global_dict():
    """Everything sympy exports, without the Python builtins (open, hex, ...) parse_expr adds."""
    names = {}
    exec("from sympy import *", names)  # what parse_expr itself does
    del names["__builtins__"], names["Q"]  # Q is sympy's assumptions object, not maths
    return {**names, "max": sympy.Max, "min": sympy.Min, "abs": sympy.Abs, "round": round}


_GLOBAL_DICT = _build_global_dict()

# Numbers come first so that the "e5" of 1e5 and the "xff" of 0xff aren't taken for names.
_NAME_RE = re.compile(
    r"0[xX][0-9a-fA-F]+|0[bB][01]+|0[oO][0-7]+|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
    r"|(?P<name>[^\W\d]\w*)(?P<call>\s*\()?"
)
# Short enough to pass for a product of variables, but never meant as one.
_ENGLISH = frozenset("of to the and for mod per how who why day hex bin oct".split())
_FUNCTION_LETTERS = frozenset("fghFGH")  # f(x) is a function, where x(x+1) is a product


def _is_greek(name):
    try:
        return bool(unicodedata.lookup(f"GREEK SMALL LETTER {name}"))
    except KeyError:
        return False


def _unknown_word(name, called):
    message = f"don't understand {name!r}"
    if close := difflib.get_close_matches(name.lower(), FUNCTION_NAMES, n=1, cutoff=0.7):
        message += f"; did you mean {close[0]!r}?"
    elif not called and name.isalpha() and name.lower() not in _ENGLISH and len(name) <= 4:
        message += f" (if it is a product, write {'*'.join(name)})"
    return AlgebraError(message)


def _resolve_names(text, known):
    """Decide what every name in ``text`` means, returning (text, names for parse_expr).

    Left alone, sympy multiplies the letters of any name it doesn't know, so a misread word
    becomes a plausible-looking answer. Only names that could really be a product, such as
    ``xy``, are left for it to split."""
    text = re.sub(r"\blambda\b", "lamda", text)  # a Python keyword
    text = re.sub(
        r"(?<![^\W\d])([^\W\d_])(\s*\()",
        lambda m: m.group() if m.group(1) in known or m.group(1) in _FUNCTION_LETTERS
        or callable(_GLOBAL_DICT.get(m.group(1))) else f"{m.group(1)}*{m.group(2)}",
        text,
    )
    symbols = {}
    for m in _NAME_RE.finditer(text):
        name, called = m.group("name"), bool(m.group("call"))
        if name is None or name in known or name in ("True", "False", "None"):
            continue
        if name in _GLOBAL_DICT and (called or not callable(_GLOBAL_DICT[name])):
            continue
        if len(name) == 1 or _is_greek(name) or (re.fullmatch(r"[^\W\d]+_?\w*", name) and not name.isalpha()):
            if called and name not in _FUNCTION_LETTERS:
                raise _unknown_word(name, called)
            symbols[name] = sympy.Function(name) if called else sympy.Symbol(name)
        elif name in _GLOBAL_DICT:
            continue  # a function applied without brackets, as in "sin x"
        elif called or len(name) > 3 or name.lower() in _ENGLISH or keyword.iskeyword(name):
            raise _unknown_word(name, called)
    return text, symbols


@contextmanager
def _sympy_errors():
    """Report whatever sympy raises as an AlgebraError, leaving our own errors alone."""
    try:
        yield
    except CalcError:
        raise
    except Exception as e:
        raise AlgebraError(str(e)) from e


def to_sympy(text, funcs=None, names=()):
    """``names`` are read as plain symbols whatever they normally mean or however long they
    are: session variables, or the ``i`` of ``sum i^2 from i=1 to 10``."""
    text = text.strip()
    if not text:
        raise AlgebraError("empty expression")
    known = {
        **_LOCAL_DICT,
        **{name: sympy.Symbol(name) for name in names},
        # Prevents implicit multiplication from parsing unknown function calls as multiplication (e.g. f(3) as f*3).
        **{name: sympy.Function(name) for name in funcs or ()},
    }
    text, symbols = _resolve_names(text, known)
    try:
        # A copy of the globals, because evaluating adds the Python builtins to them.
        result = parse_expr(text, transformations=_TRANSFORMATIONS, local_dict={**known, **symbols},
                            global_dict=dict(_GLOBAL_DICT), evaluate=True)
    except Exception as e:
        raise AlgebraError(f"could not parse {text!r}: {e}") from e
    if isinstance(result, type) or (callable(result) and not isinstance(result, sympy.Basic)):
        raise AlgebraError(f"{text!r} is a function; give it an argument, e.g. {text}(x)")
    return sympy.Tuple(*result) if isinstance(result, (tuple, list)) else result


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


def prepare_expr(text, context=None, funcs=None, protect=None):
    """Parse text to sympy, expand user functions, and fold in context (if given)."""
    protected = [protect] if isinstance(protect, str) else protect or ()
    return substitute_context(_prepare(text, funcs, context, *protected), context, protect=protect)


def _prepare(text, funcs, context=None, *names):
    """Parse text and expand user functions. ``names`` are extra symbols; None is ignored."""
    names = [*(context or ()), *(n for n in names if n)]
    return substitute_functions(to_sympy(text, funcs, names), funcs)


def do_define(body_text, params, context=None, funcs=None):
    """Parse a user-defined function body (the RHS of ``f(x) = ...``), expanding any
    functions it calls and folding in session variables other than its own parameters."""
    return prepare_expr(body_text, context=context, funcs=funcs, protect=params)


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
    if not var and context:
        candidate = substitute_context(expr, context)
        if len(candidate.free_symbols) == 1:
            return next(iter(candidate.free_symbols)), candidate
    sym = resolve_var(expr, var)
    return sym, substitute_context(expr, context, protect=sym.name)


def do_simplify(text, context=None, funcs=None):
    with _sympy_errors():
        return sympy.simplify(prepare_expr(text, context=context, funcs=funcs))


do_eval = do_simplify


def do_diff(text, var=None, order=1, context=None, funcs=None):
    sym, expr = resolve_working_var(_prepare(text, funcs, context, var), var, context)
    with _sympy_errors():
        return sympy.diff(expr, sym, order)


_INF_ALIASES = {
    "infinity": sympy.oo, "inf": sympy.oo, "oo": sympy.oo,
    "-infinity": -sympy.oo, "-inf": -sympy.oo, "-oo": -sympy.oo,
}


def _parse_bound_value(text, context=None, funcs=None):
    text = str(text).strip()
    return _INF_ALIASES.get(text.lower()) or prepare_expr(text, context=context, funcs=funcs)


def _evaluate_numerically(expr):
    """Evaluate an Integral or Sum that has no closed form, or raise AlgebraError."""
    try:
        # strict makes sympy raise rather than return digits it can't vouch for.
        value = expr.evalf(12, strict=True)
    except Exception as e:
        raise AlgebraError(f"numeric evaluation failed: {e}") from e
    if not value.is_number or not value.is_finite or value.has(sympy.Integral, sympy.Sum):
        raise AlgebraError("numeric evaluation did not converge")
    return value


def do_integrate(text, var=None, context=None, funcs=None, lower=None, upper=None):
    if (lower is None) != (upper is None):
        raise AlgebraError("a definite integral needs both a lower and an upper bound")
    sym, expr = resolve_working_var(_prepare(text, funcs, context, var), var, context)
    with _sympy_errors():
        bounds = sym if lower is None else (
            sym, _parse_bound_value(lower, context, funcs), _parse_bound_value(upper, context, funcs)
        )
        result = sympy.integrate(expr, bounds)
    if result is sympy.nan:
        raise InputError("this integral does not converge")
    if not result.has(sympy.Integral):
        return result
    if lower is not None and not result.free_symbols:
        return _evaluate_numerically(sympy.Integral(expr, bounds))
    raise AlgebraError("sympy could not evaluate this integral in closed form")


_RELATIONAL_OPS = (
    ("==", sympy.Eq), ("!=", sympy.Ne),
    ("<=", sympy.Le), (">=", sympy.Ge),
    ("<", sympy.Lt), (">", sympy.Gt),
    ("=", sympy.Eq),
)


def _parse_equation(text, funcs=None, context=None, *names):
    text = text.strip()
    for op, rel in _RELATIONAL_OPS:
        if op in text:
            lhs, rhs = text.split(op, 1)
            return rel(_prepare(lhs, funcs, context, *names), _prepare(rhs, funcs, context, *names))
    return sympy.Eq(_prepare(text, funcs, context, *names), sympy.S.Zero)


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
        if abs(residual) <= 1e-6 and not any(abs(complex(root) - complex(r)) < 1e-6 for r in roots):
            roots.append(root)
    return roots or None


def do_solve(text, var=None, context=None, funcs=None):
    eq = _parse_equation(text, funcs, context, var)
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
    eqs = [_parse_equation(t, funcs, context, *(var_names or ())) for t in texts]
    if var_names:
        syms = [sympy.Symbol(v) for v in var_names]
        eqs = [substitute_context(eq, context, protect=set(var_names)) for eq in eqs]
    else:
        if context:
            eqs = [substitute_context(eq, context) for eq in eqs]
        free = set().union(*(eq.free_symbols for eq in eqs))
        syms = sorted(free, key=lambda s: s.name)
    if not syms:
        raise AlgebraError("no variables to solve for")
    with _sympy_errors():
        return syms, sympy.solve(eqs, syms, dict=True)


def _parse_limit_point(text, context, funcs):
    text = text.strip()
    direction = None
    if len(text) > 1 and text[-1] in "+-":
        direction = text[-1]
        text = text[:-1].strip()
    return _parse_bound_value(text, context, funcs), direction


def do_limit(text, var=None, point=None, direction=None, context=None, funcs=None):
    if not point:
        raise AlgebraError("a limit point is required, e.g. 'as x -> 0' or --point 0")
    sym, expr = resolve_working_var(_prepare(text, funcs, context, var), var, context)
    pt, point_dir = _parse_limit_point(str(point), context, funcs)
    with _sympy_errors():
        return sympy.limit(expr, sym, pt, dir=direction or point_dir or "+-")


def do_factor(text, context=None, funcs=None):
    """Factor a polynomial, or an integer into primes."""
    expr = prepare_expr(text, context=context, funcs=funcs)
    with _sympy_errors():
        if not expr.is_Integer:
            return sympy.factor(expr)
        # Not factorint(visual=True): it writes every exponent out, even 1.
        powers = [sympy.Pow(p, k, evaluate=False) if k > 1 else sympy.Integer(p)
                  for p, k in sympy.factorint(expr).items()]
        return sympy.Mul(*powers, evaluate=False)


def do_expand(text, context=None, funcs=None):
    with _sympy_errors():
        return sympy.expand(prepare_expr(text, context=context, funcs=funcs))


def do_series(text, point="0", order=5, context=None, funcs=None):
    """Taylor/Laurent series with terms up to and including degree ``order``."""
    sym, expr = resolve_working_var(_prepare(text, funcs, context), None, context)
    with _sympy_errors():
        return sympy.series(expr, sym, _parse_bound_value(point, context, funcs), order + 1)


def do_sum(text, lower, upper, var=None, context=None, funcs=None):
    expr = _prepare(text, funcs, context, var)
    if not var and not expr.free_symbols:
        raise AlgebraError("no summation variable; specify one, e.g. 'from k=1 to 10'")
    sym, expr = resolve_working_var(expr, var, context)
    lo, hi = (_parse_bound_value(b, context, funcs) for b in (lower, upper))
    with _sympy_errors():
        result = sympy.summation(expr, (sym, lo, hi))
    # A Piecewise holds a closed form plus the condition it needs, e.g. a geometric series.
    if not result.has(sympy.Sum) or result.has(sympy.Piecewise):
        return result
    if result.free_symbols:
        raise AlgebraError("sympy could not evaluate this sum in closed form")
    total = sympy.Sum(expr, (sym, lo, hi))
    try:
        convergent = total.is_convergent()
    except Exception as e:
        raise AlgebraError(f"could not tell whether this sum converges: {e}") from e
    if not convergent:
        raise InputError("this sum does not converge")
    return _evaluate_numerically(total)


def do_inverse(text, context=None, funcs=None):
    """Return (variable, branches) for the inverse function; x^2 has two branches, for example."""
    sym, expr = resolve_working_var(_prepare(text, funcs, context), None, context)
    x, y = sympy.Dummy("x", real=True), sympy.Dummy("y", real=True)
    with _sympy_errors():
        branches = sympy.solve(expr.subs(sym, x) - y, x)
    # Odd roots also give complex branches; only show those if there is nothing else.
    branches = [b for b in branches if not b.has(sympy.I)] or branches
    if not branches:
        raise InputError(f"could not find a closed-form inverse of {text!r}")
    return sym, [b.subs(y, sym) for b in branches]


class Iteration(NamedTuple):
    iterates: list  # starting with the starting point
    converged: bool


class HouseholderMethod(NamedTuple):
    order: int
    step: sympy.Expr | None  # the next iterate, as an expression in sym; None if undefined
    iteration: Iteration | None = None  # None unless a starting point was given


class Householder(NamedTuple):
    sym: sympy.Symbol
    derivatives: list  # f', f'', ... up to the highest order
    methods: list[HouseholderMethod]


_MAX_ITERATIONS = 60
_MAX_HOUSEHOLDER_ORDER = 8


def _householder_steps(f, sym, max_order):
    """The next iterate, sym + d*(1/f)^(d-1)/(1/f)^(d), for d = 1..max_order; None where undefined.

    Uses (1/f)^(n) = P_n / f^(n+1) with polynomials P_n in f and its derivatives. Cancelling
    the powers of f by hand matters: 1/f blows up at the root, and leaving that to
    simplify() can produce a formula that is 0/0 exactly where we want to converge. The
    recurrence, rather than sympy.diff, gives the P_n for every order in one pass."""
    f_prime = sympy.diff(f, sym)
    current = sympy.Integer(1)
    steps = []
    for order in range(1, max_order + 1):
        previous, current = current, sympy.expand(
            sympy.diff(current, sym) * f - order * f_prime * current
        )
        # The random-point check rules out most cases without a slow simplify().
        undefined = verify_numerically(current, 0) and sympy.simplify(current) == 0
        steps.append(None if undefined else sym + order * f * previous / current)
    return steps


def _tidy(step):
    """The shortest of the formula as built and its factored and cancelled forms.

    simplify() is barely shorter and takes seconds at high orders with trig functions."""
    return min(sympy.factor(step), sympy.cancel(step), step, key=sympy.count_ops)


def _iterate(f, step, sym, start):
    # Not a library solver: sympy.nsolve and mpmath.findroot return only the root, not how many
    # steps it took, and mpmath's iterative solvers stop at order 2.
    f, step = (sympy.lambdify(sym, e, modules="mpmath") for e in (f, step))
    xs, converged = [start], False
    # Extra digits absorb the cancellation in f near a repeated root.
    with mpmath.workdps(50):
        try:
            while not converged and len(xs) <= _MAX_ITERATIONS:
                old = xs[-1]
                if f(old) == 0:
                    converged = True
                    break
                new = step(old)
                if not abs(new) < 1e100:  # also catches nan
                    break
                xs.append(new)
                converged = abs(new - old) <= 1e-14 * max(1, abs(new))
        except (ZeroDivisionError, ValueError, OverflowError):
            pass
    return Iteration([+x for x in xs], converged)  # unary + rounds back to normal precision


def do_householder(text, orders, start=None, context=None, funcs=None):
    """Householder's methods of the given orders: 1 is Newton's method and 2 is Halley's.

    They are only iterated if there is a starting point."""
    if not all(1 <= order <= _MAX_HOUSEHOLDER_ORDER for order in orders):
        raise InputError(f"order must be between 1 and {_MAX_HOUSEHOLDER_ORDER}")
    sym, eq = resolve_working_var(_parse_equation(text, funcs, context), None, context)
    if not isinstance(eq, sympy.Eq):
        raise InputError(f"{text!r} is not an expression or equation to find a root of")
    f = eq.lhs - eq.rhs
    x0 = None
    if start is not None:
        x0 = _parse_bound_value(start, context, funcs).evalf()
        if not x0.is_number or not x0.is_finite:
            raise InputError(f"the starting point must be a finite number, got {start!r}")
        if unknown := f.free_symbols - {sym}:
            names = ", ".join(sorted(s.name for s in unknown))
            raise InputError(f"can't iterate from {start} without a value for {names}")
        x0 = mpmath.mpmathify(x0)
    with _sympy_errors():
        derivatives = [sympy.diff(f, sym, n) for n in range(1, max(orders) + 1)]
        steps = _householder_steps(f, sym, max(orders))
        methods = []
        for order in orders:
            step = steps[order - 1]
            if step is None:
                methods.append(HouseholderMethod(order, None))
            else:
                iteration = None if x0 is None else _iterate(f, step, sym, x0)
                methods.append(HouseholderMethod(order, _tidy(step), iteration))
    return Householder(sym, derivatives, methods)
