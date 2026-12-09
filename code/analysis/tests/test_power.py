"""The power formulas reproduce the planning numbers printed in design_v1.tex (Sample size and power)."""
import pytest

from analysis.power import mde, tost_power_at_zero


def test_planning_numbers_of_the_design():
    s, n, J, rho = 0.158, 3080, 280, 0.1
    assert mde(s, n, J, rho, 0.05)["se"] == pytest.approx(0.0101, abs=5e-5)
    assert mde(s, n, J, rho, 0.05)["deff"] == pytest.approx(2.0)
    assert 100 * mde(s, n, J, rho, 0.05)["mde"] == pytest.approx(2.84, abs=0.01)    # "2.8 points at 0.05"
    assert 100 * mde(s, n, J, rho, 0.01)["mde"] == pytest.approx(3.46, abs=0.01)    # "3.5 at 0.01"
    assert 100 * mde(s, n, J, rho, 0.005)["mde"] == pytest.approx(3.70, abs=0.01)   # H2 "3.7 points at 0.005"
    se = mde(s, n, J, rho, 0.05)["se"]
    assert tost_power_at_zero(se, 0.05, 0.01) == pytest.approx(0.991, abs=0.001)   # "about 0.99"
    assert 100 * mde(s, 500, 280, rho, 0.05)["mde"] == pytest.approx(5.17, abs=0.02)  # H3 "5.2 at 0.05"
    assert 100 * mde(s, 500, 280, rho, 0.01)["mde"] == pytest.approx(6.31, abs=0.02)  # H3 "6.3 at 0.01"
