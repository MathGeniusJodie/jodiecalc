"""Unit conversion built on sympy.physics.units, plus a manual affine correction
for temperature -- sympy's unit system only models linear (scale-factor) units, so
Celsius/Fahrenheit<->Kelvin has to be handled by hand.
"""
from __future__ import annotations

import re

import sympy
from sympy.physics import units as u
from sympy.physics.units.systems.si import SI
from sympy.physics.units.util import convert_to
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

__all__ = ["UnitError", "convert"]

_TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application, convert_xor)

_UNIT_DICT = {name: obj for name, obj in vars(u).items() if isinstance(obj, u.Quantity)}
_UNIT_DICT.update({
    "lb": u.pound, "lbs": u.pound,
    "mph": u.mile / u.hour, "kph": u.km / u.hour, "fps": u.foot / u.second,
})


class UnitError(Exception):
    pass


def _fix_keywords(text):
    # "in" (inches) is a Python keyword; sympy's parser compiles the token stream
    # through Python's own parser, so a bare "in" identifier is a SyntaxError.
    return re.sub(r"\bin\b", "inch", text, flags=re.I)


def _parse_unit_expr(text):
    try:
        return parse_expr(_fix_keywords(text), transformations=_TRANSFORMATIONS, local_dict=_UNIT_DICT)
    except Exception as e:
        raise UnitError(f"could not parse {text!r} as a quantity/unit: {e}") from e


_TEMP_NAMES = {
    "c": "celsius", "celsius": "celsius",
    "f": "fahrenheit", "fahrenheit": "fahrenheit",
    "k": "kelvin", "kelvin": "kelvin",
}
_TEMP_VALUE_RE = re.compile(
    r"^\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*(?:deg(?:rees?)?\s*)?(c|f|k|celsius|fahrenheit|kelvin)\s*$", re.I
)
_TEMP_UNIT_RE = re.compile(r"^\s*(?:deg(?:rees?)?\s*)?(c|f|k|celsius|fahrenheit|kelvin)\s*$", re.I)


def _to_kelvin(value, unit):
    if unit == "celsius":
        return value + 273.15
    if unit == "fahrenheit":
        return (value - 32) * 5 / 9 + 273.15
    return value


def _from_kelvin(kelvin, unit):
    if unit == "celsius":
        return kelvin - 273.15
    if unit == "fahrenheit":
        return (kelvin - 273.15) * 9 / 5 + 32
    return kelvin


def _try_temperature(value_text, target_text):
    mv = _TEMP_VALUE_RE.match(value_text)
    mt = _TEMP_UNIT_RE.match(target_text)
    if not (mv and mt):
        return None
    value = float(mv.group(1))
    src_unit = _TEMP_NAMES[mv.group(2).lower()]
    dst_unit = _TEMP_NAMES[mt.group(1).lower()]
    return _from_kelvin(_to_kelvin(value, src_unit), dst_unit)


def convert(value_text, target_text):
    """Convert a quantity like '5 km' to the given target unit.

    Returns (numeric_value, target_text) so the caller can print e.g. "3.11 miles"
    using the unit label the user actually typed.
    """
    temp = _try_temperature(value_text, target_text)
    if temp is not None:
        return temp, target_text

    value_expr = _parse_unit_expr(value_text)
    target_expr = _parse_unit_expr(target_text)
    converted = convert_to(value_expr, target_expr)
    ratio = sympy.simplify(converted / target_expr)
    if not ratio.is_number:
        # convert_to() silently no-ops on incompatible dimensions instead of
        # raising, so mismatches have to be caught by checking the leftover ratio.
        dv = SI.get_dimensional_expr(value_expr)
        dt = SI.get_dimensional_expr(target_expr)
        raise UnitError(f"can't convert {value_text!r} ({dv}) to {target_text!r} ({dt}): incompatible units")
    return float(ratio), target_text
