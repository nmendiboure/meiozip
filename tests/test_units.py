"""The conversions to reduced units and back."""

import pytest

from meiozip.units import Units

YEAST = Units(b=100.0, kT=4.1, D=2.5e4)


def test_time_unit():
    assert YEAST.tau == pytest.approx(0.4)   # s


def test_values_of_the_yeast_config():
    assert YEAST.force(2.5) == pytest.approx(60.98, abs=0.01)       # RTM
    assert YEAST.stiffness(0.04) == pytest.approx(97.56, abs=0.01)  # SC
    assert YEAST.rate(0.1) == pytest.approx(0.04)                   # kon1
    assert YEAST.length(1000) == pytest.approx(10)                  # R
    assert YEAST.time(5e-5) == pytest.approx(1.25e-4)               # dt


def test_back_and_forth():
    assert YEAST.nm(YEAST.length(123.0)) == pytest.approx(123.0)
    assert YEAST.seconds(YEAST.time(7.0)) == pytest.approx(7.0)
    assert YEAST.pN(YEAST.force(2.5)) == pytest.approx(2.5)
