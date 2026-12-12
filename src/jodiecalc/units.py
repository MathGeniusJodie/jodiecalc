"""Unit conversion and unit arithmetic, built on pint.

pint supplies the unit definitions and dimensional analysis. This module translates what
people actually type into what pint expects, because pint reads some common input as
something else without complaint: "Mb" is a megabarn, "5 ft 3 in" is an area, and
"km/2 hours" is (km/2)*hours.
"""
from __future__ import annotations

import contextlib
import difflib
import math
import re

import pint

from . import fastmath
from .errors import FastMathError, InputError, UnitError

__all__ = ["UnitError", "convert", "convert_parts", "evaluate"]

# Names that pint lacks, or that it reads as something nobody means here: left alone, "Mb" is a
# megabarn, "pa" a picoyear and "AU" an absorbance unit. A name defined here beats any prefixed
# one, but lowercase abbreviations are only used where pint has no other meaning for them.
_DEFINITIONS = """
@alias bit = b
kilobyte = 1e3 * byte = kB = KB = kb
megabyte = 1e6 * byte = MB = mb
gigabyte = 1e9 * byte = GB = gb
terabyte = 1e12 * byte = TB = tb
kilobit = 1e3 * bit = kbit = Kb
megabit = 1e6 * bit = Mbit = Mb
gigabit = 1e9 * bit = Gbit = Gb
terabit = 1e12 * bit = Tbit = Tb
kibibyte = 2**10 * byte = KiB = kib
mebibyte = 2**20 * byte = MiB = mib
gibibyte = 2**30 * byte = GiB = gib
kilobit_per_second = kilobit / second = kbps
megabit_per_second = megabit / second = Mbps = mbps
gigabit_per_second = gigabit / second = Gbps = gbps
nibble = 4 * bit
astronomical_unit = 149597870700 * meter = au = AU
light_second = speed_of_light * second
light_minute = speed_of_light * minute
@alias stone = st
@alias fluid_ounce = fl_oz
@alias troy_ounce = troy_oz
@alias force_pound = pounds_force
@alias foot_pound = ft_lb = ft_lbs = foot_lb = foot_lbs
@alias molar_gas_constant = gas_constant = ideal_gas_constant
quintal = 100 * kilogram
mile_per_gallon = mile / gallon = mpg
kilometer_per_hour = kilometer / hour = kph = kmh = kmph
square_foot = foot ** 2 = ft² = sqft
square_inch = inch ** 2 = in² = sqin
square_yard = yard ** 2 = yd² = sqyd
square_mile = mile ** 2 = mi² = sqmi
square_meter = meter ** 2 = m² = sqm
square_kilometer = kilometer ** 2 = km² = sqkm
cubic_foot = foot ** 3 = ft³ = cuft
cubic_inch = inch ** 3 = in³ = cuin
cubic_meter = meter ** 3 = m³ = cbm
footcandle = lumen / foot ** 2
dozen = 12
ppb = 1e-9
kilocalorie = 1e3 * calorie = kcal = Cal
@alias british_thermal_unit = btu
@alias watt_hour = wh
megawatt_hour = 1e6 * watt_hour = MWh = mwh
gigawatt_hour = 1e9 * watt_hour = GWh = gwh
@alias hertz = hz
megahertz = 1e6 * hertz = MHz = mhz
gigahertz = 1e9 * hertz = GHz = ghz
@alias electron_volt = ev
megaelectron_volt = 1e6 * electron_volt = MeV = mev
@alias pascal = pa
megapascal = 1e6 * pascal = MPa = mpa
kilowatt = 1e3 * watt = kW = kw
kilojoule = 1e3 * joule = kJ = kj

@context fuel_economy
    [length] ** 2 -> 1 / [length] ** 2: 1 / value
    1 / [length] ** 2 -> [length] ** 2: 1 / value
@end

@context rotation
    hertz = revolution / second
@end
"""

# The cache makes loading pint's definitions several times faster from the second run on.
_registry = pint.UnitRegistry(cache_folder=":auto:", on_redefinition="ignore")
_registry.load_definitions(_DEFINITIONS.splitlines())
_registry.enable_contexts("fuel_economy")

# A temperature inside a larger unit (W/(m °C)) is a difference, not a point on the scale.
_TEMPERATURE_DIFFERENCES = {
    "celsius": "delta_degree_Celsius", "degc": "delta_degree_Celsius",
    "fahrenheit": "delta_degree_Fahrenheit", "degf": "delta_degree_Fahrenheit",
}
# Lowercase is ambiguous between bits and bytes, so answers spell out which was used.
_SPELLED_OUT = {
    "b": "bits", "kb": "kilobytes", "mb": "megabytes", "gb": "gigabytes", "tb": "terabytes",
}

# Wordings that joining the words with underscores doesn't turn into a name pint knows.
_PHRASES = [(re.compile(pattern, re.I), name) for pattern, name in (
    (r"(?<=[a-z])'s\b|\bthe\s+", ""),  # Planck's constant
    (r"\bus\s+(?=gallon|pint|cup|quart|fl|ton)", ""),
    (r"\buk\s+", "imperial "),
    (r"\bfl\.", "fl"),
    (r"\bmass\s+of\s+(?:an?\s+)?(electron|proton|neutron)\b", r"\1_mass"),
)]

_CURRENCIES = frozenset(
    "usd eur gbp jpy cad aud nzd chf cny inr krw mxn brl sek nok dkk btc eth "
    "dollar dollars euro euros yen rupee rupees yuan bitcoin".split()
)

_NUM = fastmath.NUMBER
_NAME = r"[^\W\d]\w*"
_NUM_OR_NAME_RE = re.compile(rf"(?P<num>{_NUM})|(?P<name>{_NAME})")
# Single letters are left out: they are symbols, and pint has constants such as N_A.
_WORDS_RE = re.compile(r"[^\W\d]\w+(?:(?:\s+|-)[^\W\d]\w+)+")
_FACTOR = rf"(?:{_NAME}|\([^()]*\))(?:\s*\^\s*-?\d+)?"
_DENOMINATOR_RE = re.compile(rf"/\s*((?:{_NUM}\s*)?{_FACTOR}(?:\s+{_FACTOR})*)")
_MIXED_RE = re.compile(rf"(?<=[A-Za-z])\s+(?={_NUM})")

_TEMPERATURE_RE = re.compile(
    r"^(?P<number>.*?)\s*(?P<degree>°|(?<![A-Za-z])deg(?:rees?)?)?\s*"
    r"(?<![A-Za-z_])(?P<scale>celsius|centigrade|fahrenheit|kelvins?|rankine|[cfk])$", re.I
)
_DEGREE_SCALE_RE = re.compile(
    r"(?:°\s*|(?<![A-Za-z])deg(?:rees?)?\s+)(?:(c|celsius|centigrade)|f|fahrenheit)\b", re.I
)
_SCALES = {"c": "degree_Celsius", "f": "degree_Fahrenheit", "k": "kelvin", "r": "degree_Rankine"}

_ANGULAR_RE = re.compile(r"\b(?:radian|degree|turn|revolutions_per_(?:minute|second))\b")


def _pint_name(name):
    for candidate in (name, name.lower()):
        # Symbols of offset units can't take a prefix, which pint reports as its own error.
        with contextlib.suppress(pint.UndefinedUnitError, pint.errors.OffsetUnitCalculusError):
            if canonical := _registry.get_name(candidate):
                return canonical
    return None


def _canonical_name(name):
    lower = name.lower()
    if lower in _CURRENCIES:
        raise InputError("can't convert currencies: exchange rates need live data")
    if canonical := _TEMPERATURE_DIFFERENCES.get(lower) or _pint_name(name):
        return canonical
    close = difflib.get_close_matches(lower, [u for u in dir(_registry) if len(u) > 2], n=1, cutoff=0.75)
    raise UnitError(f"unknown unit {name!r}" + (f"; did you mean {close[0]!r}?" if close else ""))


def _join_words(m):
    """Turn "nautical miles" into nautical_mile, taking the longest names that pint knows."""
    words, joined = re.split(r"\s+|-", m.group()), []
    while words:
        for count in range(len(words), 1, -1):
            if name := _pint_name("_".join(words[:count])):
                joined.append(name)
                del words[:count]
                break
        else:
            joined.append(words.pop(0))
    return " ".join(joined)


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
    text = _DEGREE_SCALE_RE.sub(lambda m: " degC" if m.group(1) else " degF", text)
    text = text.replace("°", " degree ")
    for pattern, name in _PHRASES:
        text = pattern.sub(name, text)
    text = _WORDS_RE.sub(_join_words, text)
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


def _parse(text, source):
    try:
        return _registry.Quantity(_registry.parse_expression(source))
    except Exception as e:  # pint leaks tokenizer and arithmetic errors for malformed input
        raise UnitError(f"could not read {text!r} as a quantity: {e}") from e


@contextlib.contextmanager
def _parsed(*texts):
    """Quantities for texts such as "5 ft 3 in"; a bare unit counts as one of itself.

    Convert them inside the ``with``: pint counts a cycle as 1 and a revolution as 2*pi, so
    without the context that is active there, 1 Hz comes out as 9.5 rpm."""
    if not all(text.strip() for text in texts):
        raise UnitError("missing a quantity or unit")
    sources = [_to_pint_syntax(text) for text in texts]
    contexts = ["rotation"] if any(map(_ANGULAR_RE.search, sources)) else []
    with _registry.context(*contexts):
        yield [_parse(text, source) for text, source in zip(texts, sources)]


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


_OUNCE_RE = re.compile(r"(?<![A-Za-z])(?:oz|ounces?)\b", re.I)


def _convert(value_text, target_text):
    source, target = _temperature(value_text), _temperature(target_text)
    if source and target:
        return source[0].to(target[0].units).magnitude
    readings = [(value_text, target_text)]
    if _OUNCE_RE.search(f"{value_text} {target_text}"):  # "8 oz to ml" means fluid ounces
        readings += [(_OUNCE_RE.sub(" fluid_ounce", value_text), target_text),
                     (value_text, _OUNCE_RE.sub(" fluid_ounce", target_text))]
    dimensions = []
    for reading in readings:
        with _parsed(*reading) as (quantity, unit):
            if quantity.is_compatible_with(unit):
                return quantity.to(unit.units).magnitude / unit.magnitude
            dimensions.append((quantity.dimensionality, unit.dimensionality))
    source_dimension, target_dimension = dimensions[0]
    raise UnitError(
        f"can't convert {value_text!r} ({source_dimension}) "
        f"to {target_text!r} ({target_dimension}): incompatible units"
    )


def _label(target_text):
    return _SPELLED_OUT.get(target_text, target_text)


def convert(value_text, target_text):
    """Convert a quantity like '5 km' to the given target unit.

    Returns (numeric_value, target_text) so the caller can print e.g. "3.11 miles"
    using the unit label the user actually typed.
    """
    return _convert(value_text, target_text), _label(target_text)


def convert_parts(value_text, target_text):
    """Convert to a target that may name several units, e.g. 180 cm to "feet and inches".

    Returns [(value, label), ...], largest unit first, with whole numbers in all but the last."""
    targets = [t for t in re.split(r"\s*(?:,|\+|&|\band\b)\s*", target_text.strip(), flags=re.I) if t]
    if len(targets) < 2:
        return [convert(value_text, target_text)]
    targets = sorted(targets, key=lambda t: _convert(t, targets[0]), reverse=True)
    # Counting in the smallest unit, rounded, avoids answers like 5 ft 12 in.
    remaining = float(f"{_convert(value_text, targets[-1]):.12g}")
    sign, remaining = math.copysign(1, remaining), abs(remaining)
    parts = []
    for target in targets[:-1]:
        size = float(f"{_convert(target, targets[-1]):.12g}")
        count, remaining = divmod(remaining, size)
        parts.append((int(count), _label(target)))
    parts.append((float(f"{remaining:.10g}"), _label(targets[-1])))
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
        return _forms(temperature[0], text)
    with _parsed(text) as (quantity,):
        return _forms(quantity, text)


def _forms(quantity, text):
    if quantity.dimensionless and len(quantity.unit_items()) != 1:
        return [(quantity.to("dimensionless").magnitude, "")]
    base = quantity.to_base_units()
    if base.units == quantity.units:
        results = [quantity]
    else:
        results = [quantity, base] if re.search(r"\d", text) else [base]
    return [(q.magnitude, f"{q.units:~P}") for q in results]
