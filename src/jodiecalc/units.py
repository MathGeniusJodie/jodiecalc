"""Unit conversion and unit arithmetic, built on pint.

pint supplies the unit definitions and dimensional analysis. This module translates what
people actually type into what pint expects, because pint reads some common input as
something else without complaint: "Mb" is a megabarn, "5 ft 3 in" is an area, and
"km/2 hours" is (km/2)*hours.
"""
from __future__ import annotations

import difflib
import math
import re

import pint

from . import fastmath
from .errors import FastMathError, InputError, UnitError

__all__ = ["UnitError", "convert", "convert_mixed", "evaluate", "split_mixed_target"]

# The cache makes loading the definitions several times faster from the second run on.
_registry = pint.UnitRegistry(cache_folder=":auto:")

# Names that pint lacks, or that it reads as something nobody means here.
_ALIASES = {
    "b": "bit", "kb": "kilobyte", "mb": "megabyte", "gb": "gigabyte", "tb": "terabyte",
    "Kb": "kilobit", "Mb": "megabit", "Gb": "gigabit", "Tb": "terabit", "KB": "kilobyte",
    "AU": "astronomical_unit", "Cal": "kilocalorie", "st": "stone", "stones": "stone",
    "mpg": "(mile/gallon)", "floz": "fluid_ounce", "nibble": "(4*bit)", "nibbles": "(4*bit)",
    "sqft": "foot^2", "sqin": "inch^2", "sqm": "meter^2", "sqkm": "kilometer^2",
    "sqmi": "mile^2", "sqyd": "yard^2", "cuft": "foot^3", "cuin": "inch^3", "cbm": "meter^3",
    "kmh": "(kilometer/hour)", "kmph": "(kilometer/hour)", "footcandle": "(lumen/foot^2)",
    "quintal": "(100*kilogram)", "quintals": "(100*kilogram)", "ppb": "(1e-9)", "dozen": "(12)",
    # A temperature inside a larger unit (W/(m °C)) is a difference, not a point on the scale.
    "celsius": "delta_degree_Celsius", "degC": "delta_degree_Celsius",
    "fahrenheit": "delta_degree_Fahrenheit", "degF": "delta_degree_Fahrenheit",
}
# Lowercase is ambiguous between bits and bytes, so answers spell out which was used.
_SPELLED_OUT = {
    "b": "bits", "kb": "kilobytes", "mb": "megabytes", "gb": "gigabytes", "tb": "terabytes",
}
# Tried only when the exact spelling means nothing, so "mW" stays milliwatt.
_LOWERCASE_ALIASES = {
    "wh": "watt_hour", "kwh": "kilowatt_hour", "mwh": "megawatt_hour", "gwh": "gigawatt_hour",
    "btu": "british_thermal_unit", "btus": "british_thermal_unit",
    "hz": "hertz", "khz": "kilohertz", "mhz": "megahertz", "ghz": "gigahertz",
    "ev": "electron_volt", "kev": "kiloelectron_volt", "mev": "megaelectron_volt",
    "pa": "pascal", "kpa": "kilopascal", "hpa": "hectopascal", "mpa": "megapascal",
    "kw": "kilowatt", "kj": "kilojoule", "kib": "kibibyte", "mib": "mebibyte", "gib": "gibibyte",
    "mbps": "(megabit/second)", "gbps": "(gigabit/second)", "kbps": "(kilobit/second)",
}

# Multi-word names, and constants that can be used as units ("2 times the speed of light").
_PHRASES = [(re.compile(rf"\b(?:the\s+)?{pattern}\b", re.I), name) for pattern, name in (
    (r"speed\s+of\s+light", "speed_of_light"),
    (r"planck(?:'?s)?\s+constant", "planck_constant"),
    (r"(?:gravitational\s+constant|constant\s+of\s+gravitation)", "newtonian_constant_of_gravitation"),
    (r"boltzmann(?:'?s)?\s+constant", "boltzmann_constant"),
    (r"stefan[\s-]+boltzmann\s+constant", "stefan_boltzmann_constant"),
    (r"avogadro(?:'?s)?\s+(?:number|constant)", "avogadro_constant"),
    (r"(?:ideal\s+|molar\s+)?gas\s+constant", "molar_gas_constant"),
    (r"elementary\s+charge", "elementary_charge"),
    (r"standard\s+gravity", "standard_gravity"),
    (r"(?:mass\s+of\s+(?:an?\s+|the\s+)?electron|electron\s+mass)", "electron_mass"),
    (r"(?:mass\s+of\s+(?:an?\s+|the\s+)?proton|proton\s+mass)", "proton_mass"),
    (r"(?:mass\s+of\s+(?:an?\s+|the\s+)?neutron|neutron\s+mass)", "neutron_mass"),
    (r"(?:imperial|uk)\s+gallons?", "imperial_gallon"),
    (r"(?:imperial|uk)\s+pints?", "imperial_pint"),
    (r"(?:imperial|uk)\s+cups?", "imperial_cup"),
    (r"(?:imperial|uk)\s+(?:fl(?:uid)?\.?\s*)(?:ounces?|oz)", "imperial_fluid_ounce"),
    (r"us\s+(?=gallon|pint|cup|quart|fl|ton)", ""),
    (r"fl(?:uid)?[\s._]+(?:ounces?|oz)", "fluid_ounce"),
    (r"troy\s+(?:ounces?|oz)", "troy_ounce"),
    (r"nautical\s+miles?", "nautical_mile"),
    (r"light[\s-]+years?", "light_year"),
    (r"light[\s-]+seconds?", "(speed_of_light*second)"),
    (r"light[\s-]+minutes?", "(speed_of_light*minute)"),
    (r"astronomical\s+units?", "astronomical_unit"),
    (r"metric\s+tons?", "metric_ton"),
    (r"short\s+tons?", "short_ton"),
    (r"long\s+tons?", "long_ton"),
    (r"(?:foot|ft)[\s-]+(?:pounds?|lbs?)", "foot_pound"),
    (r"metric\s+horsepower", "metric_horsepower"),
    (r"pounds?[\s-]+force", "force_pound"),
    (r"electron[\s-]+volts?", "electron_volt"),
    (r"(watt|kilowatt|megawatt|gigawatt)[\s-]+hours?", r"\1_hour"),
)]

_CURRENCIES = frozenset(
    "usd eur gbp jpy cad aud nzd chf cny inr krw mxn brl sek nok dkk btc eth "
    "dollar dollars euro euros yen rupee rupees yuan bitcoin".split()
)

_NUM = r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_NAME = r"[^\W\d]\w*"
_NUM_OR_NAME_RE = re.compile(rf"(?P<num>{_NUM})|(?P<name>{_NAME})")
_FACTOR = rf"(?:{_NAME}|\([^()]*\))(?:\s*\^\s*-?\d+)?"
_DENOMINATOR_RE = re.compile(rf"/\s*((?:{_NUM}\s*)?{_FACTOR}(?:\s+{_FACTOR})*)")
_MIXED_RE = re.compile(rf"(?<=[A-Za-z])\s+(?={_NUM})")

_TEMPERATURE_RE = re.compile(
    r"^(?P<number>.*?)\s*(?P<degree>°|\bdeg(?:rees?)?|(?<=\d)deg(?:rees?)?)?\s*"
    r"(?<![A-Za-z_])(?P<scale>celsius|centigrade|fahrenheit|kelvins?|rankine|[cfk])$", re.I
)
_SCALES = {"c": "degree_Celsius", "f": "degree_Fahrenheit", "k": "kelvin", "r": "degree_Rankine"}

_ANGLES = frozenset({"radian", "degree", "revolution", "revolutions_per_minute", "revolutions_per_second"})


def _canonical_name(name):
    """Pint's name for a unit, or an expression in pint's names."""
    if name.lower() in _CURRENCIES:
        raise InputError("can't convert currencies: exchange rates need live data")
    lower = name.lower()
    if name in _ALIASES:
        return _ALIASES[name]
    for candidate in (name, lower):
        try:
            if canonical := _registry.get_name(candidate):
                return canonical
        except (pint.UndefinedUnitError, pint.errors.OffsetUnitCalculusError):
            pass
        if lower in _LOWERCASE_ALIASES:
            return _LOWERCASE_ALIASES[lower]
    if lower in _ALIASES:
        return _ALIASES[lower]
    close = difflib.get_close_matches(lower, [u for u in dir(_registry) if len(u) > 2], n=1, cutoff=0.75)
    raise UnitError(f"unknown unit {name!r}" + (f"; did you mean {close[0]!r}?" if close else ""))


def _split_number(text):
    """Split "2*pi rad" into (6.28..., "rad"); the number is None if there isn't one."""
    for m in _NUM_OR_NAME_RE.finditer(text):
        name = m.group("name")
        if not name or name in fastmath.CONSTANTS or re.match(r"\s*\(", text[m.end():]):
            continue
        break
    else:
        return None, text
    try:
        number = fastmath.evaluate(text[: m.start()])
    except FastMathError:
        return None, text
    if isinstance(number, complex) or not math.isfinite(number):
        raise UnitError(f"{text[: m.start()].strip()!r} is not a real number")
    return number, text[m.start():]


def _to_pint_syntax(text):
    text = re.sub(r"(?<=\d)\s*(?:''|\"|″)", " inch ", text)
    text = re.sub(r"(?<=\d)\s*['′]", " foot ", text)
    text = text.replace("**", "^").replace("²", "^2").replace("³", "^3")
    text = re.sub(r"(?:°|\bdeg(?:rees?)?\s+|(?<=\d)deg(?:rees?)?\s+)(?:c|celsius|centigrade)\b", " degC", text, flags=re.I)
    text = re.sub(r"(?:°|\bdeg(?:rees?)?\s+|(?<=\d)deg(?:rees?)?\s+)(?:f|fahrenheit)\b", " degF", text, flags=re.I)
    text = text.replace("°", " degree ")
    for pattern, name in _PHRASES:
        text = pattern.sub(name, text)
    text = re.sub(rf"\b(?:square|sq)\b\.?\s*({_NAME})", r"\1^2", text, flags=re.I)
    text = re.sub(rf"\b(?:cubic|cu)\b\.?\s*({_NAME})", r"\1^3", text, flags=re.I)
    text = re.sub(r"\s+squared\b", "^2", text, flags=re.I)
    text = re.sub(r"\s+cubed\b", "^3", text, flags=re.I)
    text = re.sub(r"\bper\b", "/", text, flags=re.I)
    text = re.sub(r"\s+(?:and|plus)\s+", " + ", text, flags=re.I)

    number, rest = _split_number(text.strip())
    rest = _NUM_OR_NAME_RE.sub(lambda m: m.group() if m.group("num") else _canonical_name(m.group()), rest)
    # What follows a slash is all denominator: J/kg K, L/100 km, km/2 hours.
    rest = _DENOMINATOR_RE.sub(
        lambda m: "/(" + re.sub(r"(?<=[\w)])\s+(?=[\w(])|(?<=\d)(?=[^\W\d])(?!e[+-]?\d)", "*", m.group(1).strip()) + ")",
        rest,
    )
    if number is None:
        return rest
    rest, mixed = _MIXED_RE.subn(" + ", rest)
    if mixed and number < 0:  # -5 ft 3 in is -(5 ft + 3 in)
        return f"-(({-number!r}) {rest})"
    return f"({number!r}) {rest}"


def _parse(text):
    """Parse a quantity such as "5 ft 3 in", or a unit, which counts as one of itself."""
    if not text.strip():
        raise UnitError("missing a quantity or unit")
    try:
        return _registry.Quantity(_registry.parse_expression(_to_pint_syntax(text)))
    except (UnitError, InputError):
        raise
    except Exception as e:  # pint leaks tokenizer and arithmetic errors for malformed input
        raise UnitError(f"could not read {text!r} as a quantity: {e}") from e


def _temperature(text):
    """Read a point on a temperature scale as (quantity, whether the scale was spelled out).

    A lone letter is only weak evidence, since C and F are also coulombs and farads."""
    m = _TEMPERATURE_RE.match(re.sub(r"\bdeg([CF])$", r"deg \1", text.strip()))
    if not m:
        return None
    number = 1
    if m.group("number"):
        try:
            number = fastmath.evaluate(m.group("number"))
        except FastMathError:
            return None
    quantity = _registry.Quantity(number, _SCALES[m.group("scale")[0].lower()])
    if quantity.to("kelvin").magnitude < -1e-9:
        raise InputError(f"{text.strip()!r} is below absolute zero")
    return quantity, bool(m.group("degree")) or len(m.group("scale")) > 1


def _has_unit(quantity, names):
    return any(str(unit) in names for unit in quantity.units._units)


def _ratio(quantity, target):
    """How many of ``target`` make up ``quantity``."""
    if quantity.dimensionality == (1 / target).dimensionality == {"[length]": 2}:
        quantity = 1 / quantity  # fuel economy: L/100km to mpg
    elif quantity.dimensionality == (1 / target).dimensionality == {"[length]": -2}:
        quantity = 1 / quantity
    ratio = (quantity / target).to("dimensionless").magnitude
    # pint treats a cycle as 1 and a revolution as 2*pi, making 1 Hz come out as 9.5 rpm.
    for side, other, factor in ((quantity, target, math.tau), (target, quantity, 1 / math.tau)):
        if any(str(u).endswith("hertz") for u in side.units._units) and _has_unit(other, _ANGLES):
            ratio *= factor
    return ratio


def _convert(value_text, target_text):
    source, target = _temperature(value_text), _temperature(target_text)
    if source and target:
        return source[0].to(target[0].units).magnitude
    quantity, unit = _parse(value_text), _parse(target_text)
    try:
        return _ratio(quantity, unit)
    except pint.DimensionalityError:
        pass
    # "8 oz to ml" means fluid ounces.
    for q, u in ((value_text, target_text), (target_text, value_text)):
        if re.search(r"\b(?:oz|ounces?)\b|\doz\b", q, re.I):
            fluid = _parse(re.sub(r"(?<![A-Za-z])(?:oz|ounces?)\b", " fluid_ounce", q, flags=re.I))
            try:
                return _ratio(fluid, unit) if q is value_text else _ratio(quantity, fluid)
            except pint.DimensionalityError:
                pass
    raise UnitError(
        f"can't convert {value_text!r} ({quantity.dimensionality}) "
        f"to {target_text!r} ({unit.dimensionality}): incompatible units"
    )


def convert(value_text, target_text):
    """Convert a quantity like '5 km' to the given target unit.

    Returns (numeric_value, target_text) so the caller can print e.g. "3.11 miles"
    using the unit label the user actually typed.
    """
    return _convert(value_text, target_text), _SPELLED_OUT.get(target_text, target_text)


def split_mixed_target(target_text):
    """The units of a target such as "feet and inches"; just one for an ordinary target."""
    return [t for t in re.split(r"\s*(?:,|\+|&|\band\b)\s*", target_text.strip(), flags=re.I) if t]


def convert_mixed(value_text, targets):
    """Spread a quantity over several units, e.g. 180 cm over feet and inches.

    Returns [(value, label), ...], largest unit first, with whole numbers in all but the last."""
    targets = sorted(targets, key=lambda t: _convert(t, targets[0]), reverse=True)
    # Counting in the smallest unit, rounded, avoids answers like 5 ft 12 in.
    remaining = float(f"{_convert(value_text, targets[-1]):.12g}")
    sign, remaining = math.copysign(1, remaining), abs(remaining)
    parts = []
    for target in targets[:-1]:
        size = float(f"{_convert(target, targets[-1]):.12g}")
        count, remaining = divmod(remaining, size)
        parts.append((int(count), target))
    parts.append((float(f"{remaining:.10g}"), targets[-1]))
    if sign < 0:
        first = next((i for i, (count, _) in enumerate(parts) if count), 0)
        parts[first] = (-parts[first][0], parts[first][1])
    return parts


def evaluate(text):
    """Work out a quantity without a target unit, e.g. "5 km + 3 miles".

    Returns [(value, label), ...]: the quantity as given, then in SI base units if those differ.
    A bare name, such as "speed of light", is just given in base units."""
    temperature = _temperature(text)
    if temperature and temperature[1]:
        quantity = temperature[0]
    else:
        quantity = _parse(text)
    if quantity.dimensionless and not _has_unit(quantity, _ANGLES) and len(quantity.units._units) != 1:
        return [(quantity.to("dimensionless").magnitude, "")]
    base = quantity.to_base_units()
    if base.units == quantity.units:
        results = [quantity]
    else:
        results = [quantity, base] if re.search(r"\d", text) else [base]
    return [(q.magnitude, f"{q.units:~P}") for q in results]
