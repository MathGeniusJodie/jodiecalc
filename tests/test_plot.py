import sympy

from jodiecalc import plot


def test_blend_single_color_is_unchanged():
    assert plot._blend([(57, 135, 229)]) == (57, 135, 229)


def test_blend_identical_colors_is_unchanged():
    assert plot._blend([(57, 135, 229), (57, 135, 229)]) == (57, 135, 229)


def test_blend_two_colors_matches_linear_space_average():
    # Hand-computed via sRGB -> linear -> average -> sRGB for the R channel.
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
    assert "\x1b[38;2;" in art  # truecolor escapes present
