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


def test_do_limit_basic():
    result = algebra.do_limit("sin(x)/x", point="0")
    assert result == sympy.Integer(1)


def test_do_limit_direction_from_point_suffix():
    result = algebra.do_limit("1/x", point="0+")
    assert result == sympy.oo


def test_do_limit_infinity_alias():
    result = algebra.do_limit("1/x", point="oo")
    assert result == sympy.Integer(0)


def test_do_limit_requires_point():
    with pytest.raises(algebra.AlgebraError):
        algebra.do_limit("1/x")


def test_context_substitution_leaves_working_var_alone():
    # y is a known session value but x (the diff variable) must stay symbolic.
    result = algebra.do_diff("x**2 * y", context={"y": sympy.Integer(10)})
    assert result == sympy.sympify("20*x")


def test_context_substitution_resolves_solve_variable_automatically():
    # z is known; w is the only symbol left once z is folded in, so no --var needed.
    sym, solutions = algebra.do_solve("z + w - 20", context={"z": sympy.Integer(50)})
    assert sym.name == "w"
    assert solutions == [sympy.Integer(-30)]


def test_context_substitution_explicit_var_wins():
    result = algebra.do_diff("x * y", var="x", context={"x": sympy.Integer(3), "y": sympy.Integer(7)})
    assert result == sympy.Integer(7)
