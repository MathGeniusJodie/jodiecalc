import math

import pytest

from jodiecalc import fastmath


def ev(text):
    return fastmath.evaluate(text)


def test_basic_arithmetic():
    assert ev("4+5") == 9
    assert ev("2*3+4") == 10
    assert ev("2*(3+4)") == 14
    assert ev("2-3-4") == -5


def test_precedence_and_associativity():
    assert ev("2^3^2") == 512  # right-assoc: 2^(3^2)
    assert ev("-2^2") == -4  # unary minus binds looser than ^
    assert ev("2**10") == 1024


def test_implicit_multiplication():
    assert ev("2pi") == pytest.approx(2 * math.pi)
    assert ev("2(3+4)") == 14


def test_functions_and_constants():
    assert ev("sqrt(16)") == 4
    assert ev("sin(pi/2)") == pytest.approx(1.0)
    assert ev("log(e)") == pytest.approx(1.0)
    assert ev("log(100, 10)") == pytest.approx(2.0)
    assert ev("max(1,5,3)") == 5
    assert ev("gcd(12, 18)") == 6


def test_factorial():
    assert ev("5!") == 120
    assert ev("0!") == 1


def test_modulo_and_division():
    assert ev("10 % 3") == 1
    assert ev("10/4") == 2.5


def test_division_by_zero_falls_back():
    with pytest.raises(fastmath.FastMathError):
        ev("1/0")


def test_unknown_identifier_falls_back():
    with pytest.raises(fastmath.FastMathError):
        ev("x + 1")


def test_syntax_error_falls_back():
    with pytest.raises(fastmath.FastMathError):
        ev("2 + * 3")
    with pytest.raises(fastmath.FastMathError):
        ev("(1 + 2")


def test_format_number():
    assert fastmath.format_number(9.0) == "9"
    assert fastmath.format_number(2.5) == "2.5"
    assert fastmath.format_number(complex(3, 0)) == "3"
    assert fastmath.format_number(complex(1, 2)) == "1 + 2i"
