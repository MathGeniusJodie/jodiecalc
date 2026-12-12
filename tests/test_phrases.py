import math

import pytest
import sympy

from jodiecalc import algebra, cli
from jodiecalc.errors import AlgebraError, CalcError, LLMNotConfigured

x = sympy.Symbol("x")


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    def not_configured(mode, query):
        raise LLMNotConfigured("no key")

    monkeypatch.setattr(cli.llm, "fallback", not_configured)


def query(text, **kwargs):
    return cli.run_query(text, cli.build_parser().parse_args(["query"]), **kwargs)


@pytest.mark.parametrize("text, expected", [
    ("17 mod 5", 2), ("-17 mod 5", 3), ("2^100 mod 7", 2), ("5 choose 2", 10),
    ("20% of 50", 10), ("50 * 20%", 10), ("17 % 5", 2),
    ("mean of 1, 2, 3", 2), ("median of 4, 1 and 9", 4), ("gcd of 12 and 18", 6),
    ("1,000,000 / 4", 250000), ("gcd(100,200)", 100), ("mean of 100,200", 150),
    ("what is 5 plus 3 times 2?", 11), ("5 squared", 25), ("2 to the power of 10", 1024),
    ("square root of 16", 4), ("log base 2 of 8", 3), ("sin(30 degrees)", 0.5), ("sin(30°)", 0.5),
    ("√2 × √2", 2), ("2³", 8), ("|-5|", 5), ("2+2=", 4), ("SQRT(16)", 4), ("sin(pi/2", 1),
    ("0xff + 1", 256), ("255 in hex", 255), ("5 km to m", 5000), ("5 hp", 5), ("5 miles", 5), ("12 in to cm", 30.48),
    ("how many feet in a mile", 5280), ("speed of light in m/s", 299792458),
    ("integrate x^2 dx from 0 to 3", 9), ("limit x->0 sin(x)/x", 1),
    ("limit of 1/x as x approaches 0 from the left", -math.inf), ("x1 + x2 - x1 - x2", 0),
])
def test_numeric(text, expected):
    assert float(query(text)) == pytest.approx(expected)


@pytest.mark.parametrize("text, expected", [
    ("x(x+1)", x * (x + 1)), ("sinx", sympy.sin(x)), ("lnx", sympy.log(x)),
    ("sin^2(x)", sympy.sin(x) ** 2), ("ceil(x)", sympy.ceiling(x)),
    ("integrate x^2 dx", x**3 / 3), ("second derivative of x^4", 12 * x**2),
    ("d^2/dx^2 x^4", 12 * x**2), ("derivative of square root of x", 1 / (2 * sympy.sqrt(x))),
    ("2 gamma", 2 * sympy.Symbol("gamma")), ("gamma(5)", 24), ("xy", x * sympy.Symbol("y")),
    ("x1 + 2x2", sympy.Symbol("x1") + 2 * sympy.Symbol("x2")),
    ("diff f(x)*x", sympy.Function("f")(x) + x * sympy.Function("f")(x).diff(x)),
    ("simplify x*sin(30°)", x / 2), ("diff x*sin(30 degrees)", sympy.Rational(1, 2)),
    ("divisors of 12", sympy.Tuple(1, 2, 3, 4, 6, 12)),
])
def test_symbolic(text, expected):
    assert query(text) == expected


@pytest.mark.parametrize("text", ["hello world", "foo(3)", "17 of 5", "open(3)", "radius*2", "hex", "diff"])
def test_unknown_words_are_errors_not_products(text):
    with pytest.raises(CalcError):
        query(text)


def test_unknown_word_suggestion_survives_missing_llm():
    with pytest.raises(AlgebraError, match="did you mean 'sqrt'"):
        query("2*sqr(x)")


@pytest.mark.parametrize("text, printed", [
    ("255 in hex", "0xff"), ("255 in base 7", "513 (base 7)"), ("0xff to decimal", "255"),
    ("180 cm to feet and inches", "5 feet 10.86614173 inches"),
    ("roots of x^2 - 4", "x = -2\nx = 2"), ("find x if 2x + 3 = 7", "x = 2"),
    ("pi to 50 digits", "3.1415926535897932384626433832795028841971693993751"),
    ("100 km / 2 hours", "50 km/h\n= 13.88888889 m/s"),
])
def test_printed(text, printed, capsys):
    query(text)
    assert capsys.readouterr().out.strip() == printed


def test_guesses_are_shown(capsys):
    query("5 choose 2")
    assert "interpreting as: binomial(5, 2)" in capsys.readouterr().err
    query("5*2")
    assert capsys.readouterr().err == ""


def test_long_session_names():
    assert query("rate*2", context={"rate": 5}) == 10
    assert query("mean of 1, 2, 3", context={"rate": 5}) == 2
    assert algebra.do_define("rate*2", ["rate"]) == 2 * sympy.Symbol("rate")


@pytest.mark.parametrize("argv, printed", [
    (["-x^2"], "  2\n-x"), (["convert", "5 km", "m"], "5000 m"), (["convert", "5", "km", "to", "m"], "5000 m"),
])
def test_command_line(argv, printed, capsys):
    assert cli.main(argv) == 0
    assert capsys.readouterr().out.rstrip() == printed
