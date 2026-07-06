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


def test_do_integrate_definite():
    result = algebra.do_integrate("x**2", lower="0", upper="1")
    assert result == sympy.Rational(1, 3)


def test_do_integrate_definite_infinite_bound():
    result = algebra.do_integrate("exp(-x)", lower="0", upper="oo")
    assert result == sympy.Integer(1)


def test_do_integrate_definite_requires_both_bounds():
    with pytest.raises(algebra.AlgebraError):
        algebra.do_integrate("x**2", lower="0")


def test_do_define_and_call_function():
    body = algebra.do_define("x**2 + 1", ["x"])
    funcs = {"f": (["x"], body)}
    assert algebra.do_eval("f(3)", funcs=funcs) == sympy.Integer(10)
    assert algebra.do_diff("f(x)", funcs=funcs) == sympy.sympify("2*x")


def test_do_define_multi_arg_function():
    body = algebra.do_define("x**2 + y**2", ["x", "y"])
    funcs = {"h": (["x", "y"], body)}
    assert algebra.do_eval("h(3, 4)", funcs=funcs) == sympy.Integer(25)


def test_do_define_can_reference_earlier_function():
    fbody = algebra.do_define("x**2", ["x"])
    funcs = {"f": (["x"], fbody)}
    gbody = algebra.do_define("f(x) + 1", ["x"], funcs=funcs)
    funcs["g"] = (["x"], gbody)
    assert algebra.do_eval("g(3)", funcs=funcs) == sympy.Integer(10)


def test_substitute_functions_wrong_arity_raises():
    body = algebra.do_define("x**2", ["x"])
    funcs = {"f": (["x"], body)}
    with pytest.raises(algebra.AlgebraError):
        algebra.do_eval("f(1, 2)", funcs=funcs)


def test_do_solve_system_basic():
    syms, solutions = algebra.do_solve_system(["x+y=3", "x-y=1"])
    assert {s.name for s in syms} == {"x", "y"}
    assert solutions == [{sympy.Symbol("x"): sympy.Integer(2), sympy.Symbol("y"): sympy.Integer(1)}]


def test_do_solve_system_explicit_var_names():
    syms, solutions = algebra.do_solve_system(["x+y=3", "x-y=1"], var_names=["x", "y"])
    assert [s.name for s in syms] == ["x", "y"]
    assert solutions == [{sympy.Symbol("x"): sympy.Integer(2), sympy.Symbol("y"): sympy.Integer(1)}]


def test_do_solve_system_multiple_branches():
    syms, solutions = algebra.do_solve_system(["x^2+y^2=25", "y=x+1"])
    assert len(solutions) == 2


def test_do_solve_system_no_solution():
    _, solutions = algebra.do_solve_system(["x+y=1", "x+y=2"])
    assert solutions == []


def test_do_solve_system_context_substitution():
    syms, solutions = algebra.do_solve_system(
        ["x+y=z", "x-y=1"], context={"z": sympy.Integer(10)}
    )
    assert {s.name for s in syms} == {"x", "y"}
    assert solutions == [{sympy.Symbol("x"): sympy.Rational(11, 2), sympy.Symbol("y"): sympy.Rational(9, 2)}]


def test_do_solve_numeric_fallback_for_transcendental_equation():
    # sympy.solve can't find a closed form for x = cos(x); nsolve should still
    # land on the well-known root near 0.739 before this falls through to the LLM.
    sym, solutions = algebra.do_solve("x - cos(x)")
    assert sym.name == "x"
    assert len(solutions) == 1
    assert solutions[0] == pytest.approx(0.7390851332151607, abs=1e-8)
