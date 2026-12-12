import math
import subprocess
import sys

import pytest
import sympy

from jodiecalc import algebra, cli
from jodiecalc.errors import InputError

x = sympy.Symbol("x")


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    def fail(mode, query):
        raise AssertionError(f"reached the LLM fallback: {mode} {query!r}")

    monkeypatch.setattr(cli.llm, "fallback", fail)


def query(text, **kwargs):
    return cli.run_query(text, cli.build_parser().parse_args(["query"]), **kwargs)


@pytest.mark.parametrize("text, expected", [
    ("factor x^2 - 4", (x - 2) * (x + 2)),
    ("expand (x+1)^2", x**2 + 2 * x + 1),
    ("series sin(x)", x - x**3 / 6 + x**5 / 120),
    ("taylor e^x to order 2", 1 + x + x**2 / 2),
    ("sum k^2 from k=1 to 10", 385),
    ("sum i^2 from i=1 to 10", 385),
    ("sum of k from 1 to 10", 55),
    ("sum k for k from 1 to 10", 55),
    ("sum 1/n^2 from n=1 to oo", sympy.pi**2 / 6),
    ("inverse 2x+1", (x - 1) / 2),
])
def test_exact_results(text, expected):
    assert sympy.simplify(query(text) - expected) == 0


@pytest.mark.parametrize("text, printed", [("factor 360", " 3  2  \n2 ⋅3 ⋅5"), ("factor 7", "7"), ("factor 1", "1")])
def test_factor_integer(text, printed, capsys):
    query(text)
    assert capsys.readouterr().out.rstrip() == printed


@pytest.mark.parametrize("text, expected", [
    ("integrate x^x from 0 to 1", -sum((-n) ** -n for n in range(1, 20))),  # sophomore's dream
    ("sum 1/(n^3+n+1) from n=1 to oo", sum(1 / (n**3 + n + 1) for n in range(1, 10**6))),
])
def test_numeric_when_no_closed_form(text, expected):
    assert float(query(text)) == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("text", [
    "integrate 1/x from -1 to 1", "sum sin(n) from n=1 to oo", "sum k^2", "plot x from 0 to oo",
    "householder x^2-2 order 0", "newton x^2 < 2", "newton x^2-a from 1",
])
def test_ill_posed_requests_are_reported_not_sent_to_llm(text):
    with pytest.raises(InputError):
        query(text)


def test_inverse_shows_all_real_branches(capsys):
    query("inverse x^2")
    assert capsys.readouterr().out.splitlines() == ["f⁻¹(x) = -√x", "f⁻¹(x) = √x"]


def householder(text, order, start=None):
    return algebra.do_householder(text, (order,), start).methods[0]


def test_newton_matches_textbook_iteration():
    result = householder("x^2 = 2", 1, "1")
    assert sympy.simplify(result.step - (x - (x**2 - 2) / (2 * x))) == 0
    assert [float(v) for v in result.iteration.iterates[:3]] == pytest.approx([1, 1.5, 17 / 12])


def test_halley_matches_textbook_formula():
    f = x**3 - 2
    f1, f2 = f.diff(x), f.diff(x, 2)
    assert sympy.simplify(householder("x^3-2", 2).step - (x - 2 * f * f1 / (2 * f1**2 - f * f2))) == 0


@pytest.mark.parametrize("order", range(1, 6))
def test_householder_converges_at_every_order(order):
    result = householder("x^3 - 2", order, "1")
    assert result.iteration.converged
    assert float(result.iteration.iterates[-1]) == pytest.approx(2 ** (1 / 3), abs=1e-14)


def test_householder_without_order_shows_orders_1_to_5_and_no_iterates(capsys):
    query("householder cbrt(x)")
    out = capsys.readouterr().out
    assert [line for line in out.splitlines() if line.startswith("order")] == [
        "order 1 (Newton):", "order 2 (Halley):", "order 3:", "order 4:", "order 5:",
    ]
    assert "~" not in out and "converge" not in out


def test_householder_shows_undefined_orders(capsys):
    query("householder 1/x")
    assert "undefined" in capsys.readouterr().out


def test_starting_point_gives_one_line_result(capsys):
    assert float(query("newton x^2-2 from 1")) == pytest.approx(math.sqrt(2))
    assert capsys.readouterr().out.splitlines()[-1].startswith("~ 1.41421356")


def test_newton_reports_divergence(capsys):
    assert query("newton atan(x) from 2") is None
    assert "did not converge from 2" in capsys.readouterr().out


def test_session_variables_reach_new_commands():
    assert query("sum k from k=1 to n", context={"n": sympy.Integer(4), "k": sympy.Integer(9)}) == 10


@pytest.mark.parametrize("argv, labels", [
    (["plot x^2 from 0 to 2pi"], ["x^2"]),
    (["plot", "x^2", "from", "0", "to", "2pi"], ["x^2"]),
    (["plot", "sin(x)", "cos(x)", "from x=0 to 2pi"], ["sin(x)", "cos(x)"]),
    (["plot", "sin(x)", "cos(x)", "from", "0", "to", "2pi"], ["sin(x)", "cos(x)"]),
])
def test_plot_range(argv, labels, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "run_plot", lambda exprs, xmin, xmax, *a, **k: seen.append((exprs, xmin, xmax)))
    assert cli.main(argv) == 0
    assert seen == [(labels, 0, 2 * math.pi)]


def test_integrate_subcommand_understands_range(capsys):
    assert cli.main(["integrate", "x^2", "from", "0", "to", "1"]) == 0
    assert capsys.readouterr().out.splitlines()[0] == "1/3"


@pytest.mark.parametrize("order", range(1, 6))
def test_householder_is_stable_at_a_root_with_fractional_powers(order):
    # x^(3/2) = -4 has only complex roots; simplify() used to make the step 0/0 there.
    result = householder("x^2/sqrt(x)+4", order, "-1+2i")
    assert result.iteration.converged
    assert abs(complex(result.iteration.iterates[-1]) ** 1.5 + 4) < 1e-12


@pytest.mark.parametrize("start", ["1", "2", "1.001"])
def test_newton_handles_repeated_root(start):
    result = householder("x^2 - 2x + 1", 1, start)
    assert result.iteration.converged
    assert float(result.iteration.iterates[-1]) == pytest.approx(1, abs=1e-12)


def test_session_variables_reach_bounds_everywhere():
    context = {"a": sympy.Integer(2)}
    assert query("integrate x from 0 to a", context=context) == 2
    assert query("limit x^2 as x -> a", context=context) == 4


def test_explicit_variable_overrides_imaginary_unit():
    i = sympy.Symbol("i")
    assert query("diff i^2 for i") == 2 * i
    assert query("integrate i^2 from i=0 to 1") == sympy.Rational(1, 3)


def test_integrate_flag_combines_with_range_text(capsys):
    assert cli.main(["integrate", "x*y from 0 to 2", "--var", "x"]) == 0
    assert capsys.readouterr().out.strip() == "2⋅y"


def test_repl_plot_does_not_load_sympy():
    code = (
        "import sys, jodiecalc.cli as c; c._setup_history = lambda: None; c.main([]); "
        "assert 'sympy.core' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], input="plot x^2\nexit\n", text=True, check=True, capture_output=True)
