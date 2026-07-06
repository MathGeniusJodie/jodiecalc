import pytest
import sympy

from jodiecalc import algebra


def test_to_sympy_basic():
    expr = algebra.to_sympy("x^2 + 2x + 1")
    assert expr.equals(sympy.sympify("x**2 + 2*x + 1"))


def test_do_simplify():
    result = algebra.do_simplify("(x**2 - 1)/(x - 1)")
    assert result == sympy.sympify("x + 1")


def test_do_diff_default_var():
    result = algebra.do_diff("x**3 + 2*x")
    assert result == sympy.sympify("3*x**2 + 2")


def test_do_diff_explicit_var_and_order():
    result = algebra.do_diff("x**2 * y", var="y")
    assert result == sympy.sympify("x**2")
    result2 = algebra.do_diff("x**4", order=2)
    assert result2 == sympy.sympify("12*x**2")


def test_do_integrate():
    result = algebra.do_integrate("2*x")
    assert result == sympy.sympify("x**2")


def test_do_integrate_unsupported_raises():
    with pytest.raises(algebra.AlgebraError):
        algebra.do_integrate("exp(sin(x))")


def test_do_integrate_internal_sympy_error_becomes_algebra_error():
    # This expression parses fine but trips a sympy internal exception
    # (meijerint._CoeffExpValueError, not AlgebraError/NotImplementedError)
    # deep in its integration algorithm; do_integrate must still surface it
    # as an AlgebraError so callers can fall back to the LLM instead of
    # crashing with a raw traceback.
    with pytest.raises(algebra.AlgebraError):
        algebra.do_integrate("1/(x**2+1)**0.5")


def test_do_solve_equation_with_equals():
    sym, solutions = algebra.do_solve("x^2 - 4 = 0")
    assert sym.name == "x"
    assert set(solutions) == {sympy.Integer(2), sympy.Integer(-2)}


def test_do_solve_implicit_zero():
    sym, solutions = algebra.do_solve("x - 5")
    assert solutions == [sympy.Integer(5)]


def test_resolve_var_multiple_symbols_requires_hint():
    expr = algebra.to_sympy("a + b")
    with pytest.raises(algebra.AlgebraError):
        algebra.resolve_var(expr)


def test_ln_alias():
    result = algebra.do_simplify("ln(exp(3))")
    assert result == sympy.Integer(3)
