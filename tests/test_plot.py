import pytest
import sympy

from jodiecalc import algebra, fastmath, plot
from jodiecalc.errors import FastMathError


def test_blend_single_color_is_unchanged():
    assert plot._blend([(57, 135, 229)]) == (57, 135, 229)


def test_blend_identical_colors_is_unchanged():
    assert plot._blend([(57, 135, 229), (57, 135, 229)]) == (57, 135, 229)


def test_blend_two_colors_matches_linear_space_average():
    blue = (57, 135, 229)
    aqua = (25, 158, 112)
    r, g, b = plot._blend([blue, aqua])
    assert r == 44
    assert 0 <= g <= 255 and 0 <= b <= 255


def test_render_plot_smoke():
    x = sympy.Symbol("x")
    art = plot.render_plot(
        [("sin(x)", sympy.sin(x), x), ("cos(x)", sympy.cos(x), x)],
        xmin=-6, xmax=6, width=40, height=12,
    )
    assert "sin(x)" in art
    assert "cos(x)" in art
    assert "\x1b[38;2;" in art


@pytest.mark.parametrize("text", [
    "x^2", "-x^2", "2x", "1/2x", "2(x+1)(x-1)", "2^-x", "x^3^2/1e9", "1/x", "sqrt(x)", "x^(1/3)",
    "ln(x)", "log(x, 2)", "e^(-x^2)", "sin(x)/x", "tan(pi x)", "abs(x)", "floor(x)", "atan2(x, 2)", "5",
])
def test_fast_path_plots_the_same_as_sympy(text):
    x = sympy.Symbol("x")
    slow = plot.render_plot([(text, algebra.prepare_expr(text), x)], -10, 10, width=60, height=15)
    fast = plot.render_functions([(text, fastmath.function_of_x(text))], -10, 10, width=60, height=15)
    assert fast == slow


@pytest.mark.parametrize("text", ["x(x+1)", "sin x", "t^2", "x*y", "i*x", "x % 3", "1/x + foo", "x +", ""])
def test_fast_path_declines_what_it_cannot_handle(text):
    with pytest.raises(FastMathError):
        plot.render_functions([(text, fastmath.function_of_x(text))], -10, 10)
