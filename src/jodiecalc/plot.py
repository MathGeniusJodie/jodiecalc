"""Braille-dot terminal plotting, sized to the terminal width (or a -w flag)."""
from __future__ import annotations

import math
import shutil

import sympy

__all__ = ["PlotError", "render_plot"]

# Categorical order (blue, aqua, yellow, green, violet, red, magenta, orange) and
# muted axis gray, taken from the dataviz skill's validated dark-surface palette
# (CVD-safe fixed order; terminals are dark-background far more often than not).
_PALETTE = (
    (57, 135, 229),
    (25, 158, 112),
    (201, 133, 0),
    (0, 131, 0),
    (144, 133, 233),
    (230, 103, 103),
    (213, 81, 129),
    (217, 89, 38),
)
_AXIS_COLOR = (137, 135, 129)
_RESET = "\x1b[0m"


def _srgb_to_linear(c):
    c /= 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(c):
    c = 0.0 if c < 0 else (1.0 if c > 1 else c)
    v = c * 12.92 if c <= 0.0031308 else 1.055 * (c ** (1 / 2.4)) - 0.055
    return round(v * 255)


def _blend(colors):
    """Average sRGB colors in linear light, so overlapping curves mix correctly."""
    if len(colors) == 1:
        return colors[0]
    sums = [0.0, 0.0, 0.0]
    for rgb in colors:
        for i, ch in enumerate(rgb):
            sums[i] += _srgb_to_linear(ch)
    n = len(colors)
    return tuple(_linear_to_srgb(s / n) for s in sums)


def _ansi(rgb):
    r, g, b = rgb
    return f"\x1b[38;2;{r};{g};{b}m"

# Braille cell = 2 (wide) x 4 (tall) dots; bit for (row, col) within the cell.
_DOT_BITS = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)


class PlotError(Exception):
    pass


class _Canvas:
    def __init__(self, width_chars, height_chars):
        self.wc = width_chars
        self.hc = height_chars
        self.wp = width_chars * 2
        self.hp = height_chars * 4
        self.grid = [[0] * width_chars for _ in range(height_chars)]
        # Curve colors accumulate per cell (one entry per distinct curve, for
        # blending); axis dots are tracked separately so they stay recessive
        # and never get pulled into a curve blend.
        self.curve_colors = [[None] * width_chars for _ in range(height_chars)]
        self.axis_color = [[None] * width_chars for _ in range(height_chars)]

    def set(self, px, py, color=None, axis=False):
        if px < 0 or px >= self.wp or py < 0 or py >= self.hp:
            return
        cx, cy = px // 2, py // 4
        self.grid[cy][cx] |= _DOT_BITS[py % 4][px % 2]
        if color is None:
            return
        if axis:
            self.axis_color[cy][cx] = color
            return
        cell = self.curve_colors[cy][cx]
        if cell is None:
            cell = []
            self.curve_colors[cy][cx] = cell
        if color not in cell:
            cell.append(color)

    def vline(self, px, py0, py1, color=None, axis=False):
        lo, hi = sorted((py0, py1))
        for py in range(lo, hi + 1):
            self.set(px, py, color, axis=axis)

    def render_rows(self):
        rows = []
        for cy in range(self.hc):
            chars = []
            for cx in range(self.wc):
                bits = self.grid[cy][cx]
                if not bits:
                    chars.append(" ")
                    continue
                ch = chr(0x2800 + bits)
                curves = self.curve_colors[cy][cx]
                if curves:
                    rgb = _blend(curves)
                else:
                    rgb = self.axis_color[cy][cx]
                chars.append(f"{_ansi(rgb)}{ch}{_RESET}" if rgb else ch)
            rows.append("".join(chars))
        return rows


def _fmt(v):
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.3g}"


def _sample(expr, symbol, xmin, xmax, samples):
    f = sympy.lambdify(symbol, expr, modules=["math"])
    xs, ys = [], []
    for i in range(samples):
        x = xmin + (xmax - xmin) * i / (samples - 1)
        try:
            y = f(x)
        except (ValueError, ZeroDivisionError, OverflowError, TypeError, NameError):
            # NameError covers sympy functions lambdify's "math" module doesn't know
            # (e.g. LambertW, zeta, Ei) -- treat them as unsampleable rather than crashing.
            xs.append(x)
            ys.append(None)
            continue
        if isinstance(y, complex):
            y = y.real if abs(y.imag) < 1e-9 else None
        if y is not None and (math.isnan(y) or math.isinf(y)):
            y = None
        xs.append(x)
        ys.append(y)
    return xs, ys


def render_plot(functions, xmin, xmax, ymin=None, ymax=None, width=None, height=None):
    """functions: list of (label, sympy_expr, symbol). Returns a printable string."""
    if xmin >= xmax:
        raise PlotError("xmin must be less than xmax")

    term_w, term_h = shutil.get_terminal_size(fallback=(80, 24))
    label_w = 9
    width_chars = width or max(20, term_w - label_w)
    height_chars = height or max(10, min(30, term_h - 10))

    samples = width_chars * 2
    series = []
    all_y = []
    for label, expr, symbol in functions:
        xs, ys = _sample(expr, symbol, xmin, xmax, samples)
        series.append((label, ys))
        all_y.extend(y for y in ys if y is not None)

    if not all_y:
        raise PlotError("could not sample any finite points over the given x range")

    if ymin is None or ymax is None:
        lo, hi = min(all_y), max(all_y)
        if lo == hi:
            lo, hi = lo - 1, hi + 1
        pad = (hi - lo) * 0.1
        ymin = lo - pad if ymin is None else ymin
        ymax = hi + pad if ymax is None else ymax
    if ymin >= ymax:
        raise PlotError("ymin must be less than ymax")

    canvas = _Canvas(width_chars, height_chars)

    def y_to_row(y):
        frac = (ymax - y) / (ymax - ymin)
        return max(0, min(canvas.hp - 1, round(frac * (canvas.hp - 1))))

    def x_to_col(x):
        frac = (x - xmin) / (xmax - xmin)
        return max(0, min(canvas.wp - 1, round(frac * (canvas.wp - 1))))

    if xmin <= 0 <= xmax:
        col0 = x_to_col(0)
        for py in range(canvas.hp):
            canvas.set(col0, py, _AXIS_COLOR, axis=True)
    if ymin <= 0 <= ymax:
        row0 = y_to_row(0)
        for px in range(canvas.wp):
            canvas.set(px, row0, _AXIS_COLOR, axis=True)

    legend = []
    for idx, (label, ys) in enumerate(series):
        color = _PALETTE[idx % len(_PALETTE)]
        legend.append((label, color))
        prev_row = None
        for px, y in enumerate(ys):
            if y is None:
                prev_row = None
                continue
            row = y_to_row(y)
            # A jump spanning most of the plot height is almost always a pole
            # (e.g. tan(x)), not a real near-vertical curve; don't bridge it.
            if prev_row is not None and abs(row - prev_row) < canvas.hp * 0.5:
                canvas.vline(px, prev_row, row, color)
            else:
                canvas.set(px, row, color)
            prev_row = row

    rows = canvas.render_rows()
    out = []
    label_fmt = f"{{:>{label_w - 1}}} "
    for i, row in enumerate(rows):
        if i == 0:
            out.append(label_fmt.format(_fmt(ymax)) + row)
        elif i == len(rows) - 1:
            out.append(label_fmt.format(_fmt(ymin)) + row)
        else:
            out.append(label_fmt.format("") + row)

    left, right = _fmt(xmin), _fmt(xmax)
    gap = max(1, width_chars - len(left) - len(right))
    out.append(" " * label_w + left + " " * gap + right)
    out.append("")
    for label, color in legend:
        out.append(f"{_ansi(color)}●{_RESET} {label}")
    return "\n".join(out)
