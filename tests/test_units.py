import math

import pytest

from jodiecalc import units
from jodiecalc.errors import InputError


def test_convert_length():
    value, label = units.convert("5 km", "miles")
    assert value == pytest.approx(3.106855961, rel=1e-6)
    assert label == "miles"


def test_convert_speed_compound_units():
    value, label = units.convert("60 mph", "m/s")
    assert value == pytest.approx(26.8224, rel=1e-6)
    assert label == "m/s"


def test_convert_inch_keyword_collision():
    value, label = units.convert("12 in", "cm")
    assert value == pytest.approx(30.48, rel=1e-6)
    assert label == "cm"


def test_convert_temperature():
    value, _ = units.convert("100 C", "F")
    assert value == pytest.approx(212.0)
    value, _ = units.convert("32 F", "celsius")
    assert value == pytest.approx(0.0)


def test_convert_incompatible_units_raises():
    with pytest.raises(units.UnitError):
        units.convert("5 km", "kg")


@pytest.mark.parametrize("value, target, expected", [
    ("12 in", "cm", 30.48),
    ("5 ft 3 in", "cm", 160.02),
    ("-5 ft 3 in", "cm", -160.02),
    ("5'11\"", "cm", 180.34),
    ("5 kWh", "J", 1.8e7),
    ("5 kwh", "J", 1.8e7),
    ("10 MB", "bits", 8e7),
    ("8 Mb", "MB", 1),  # not megabarns
    ("100 Mbps", "MB/s", 12.5),
    ("1 AU", "km", 149597870.7),  # not absorbance units
    ("60 Hz", "rpm", 3600),
    ("3600 rpm", "Hz", 60),
    ("60 rpm", "rad/s", 2 * math.pi),
    ("30 mpg", "L/100km", 7.840486),
    ("8 L/100km", "mpg", 29.401823),
    ("8 oz", "ml", 236.588),
    ("8 oz", "g", 226.796),
    ("10 sq ft", "m^2", 0.9290304),
    ("5 cubic feet", "liters", 141.584233),
    ("100 km/2 hours", "km/h", 50),
    ("1 J/kg K", "J/(kg*K)", 1),
    ("1 J/(g celsius)", "J/(kg K)", 1000),
    ("speed of light", "m/s", 299792458),
    ("2*pi rad", "degrees", 360),
    ("5 imperial gallons", "liters", 22.73045),
    ("3 min", "s", 180),
    ("5 KM", "Miles", 3.106856),
    ("20°C", "°F", 68),
    ("98.6 degrees fahrenheit", "celsius", 37),
    ("300 K", "C", 26.85),
])
def test_convert(value, target, expected):
    assert units.convert(value, target)[0] == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("value, targets, expected", [
    ("182.88 cm", ["ft", "in"], [(6, "ft"), (0, "in")]),  # not 5 ft 12 in
    ("182.88 cm", ["in", "ft"], [(6, "ft"), (0, "in")]),
    ("10000 s", ["hours", "minutes", "seconds"], [(2, "hours"), (46, "minutes"), (40, "seconds")]),
    ("-63 in", ["ft", "in"], [(-5, "ft"), (3, "in")]),
])
def test_convert_mixed(value, targets, expected):
    assert units.convert_mixed(value, targets) == expected


def test_unit_arithmetic():
    (value, label), (base, base_label) = units.evaluate("5 km + 3 miles")
    assert (value, label) == (pytest.approx(9.828032), "km")
    assert (base, base_label) == (pytest.approx(9828.032), "m")


def test_ambiguous_lowercase_bytes_are_spelled_out():
    assert units.convert("1 gb", "mb") == (pytest.approx(1000), "megabytes")


def test_unknown_unit_gets_a_suggestion():
    with pytest.raises(units.UnitError, match="did you mean"):
        units.convert("5 killometers", "miles")


@pytest.mark.parametrize("value, target", [("100 usd", "eur"), ("-300 C", "K")])
def test_unanswerable_conversions_are_not_sent_to_llm(value, target):
    with pytest.raises(InputError):
        units.convert(value, target)
