import pytest

from jodiecalc import units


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
