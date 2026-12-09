"""Elastic demand is monotone in price; datacenter classes drop off faster."""

import pytest

from market_sim.demand import (
    accept_probability,
    curve_params,
    price_response,
    willingness_multiple,
)

PRICES = (0.8, 1.0, 1.25, 1.5, 2.0, 3.0)


@pytest.mark.parametrize("curve", ["logistic", "constant"])
@pytest.mark.parametrize("level", ["low", "medium", "high"])
@pytest.mark.parametrize("site", ["home", "datacenter", "liquid_cooled_rack"])
def test_accept_probability_is_weakly_decreasing_in_price(curve, level, site):
    params = curve_params(curve, level, site)
    probs = [accept_probability(price, params) for price in PRICES]
    assert all(probs[i] + 1e-12 >= probs[i + 1] for i in range(len(probs) - 1))
    assert all(0.0 <= p <= 1.0 for p in probs)


@pytest.mark.parametrize("curve", ["logistic", "constant"])
@pytest.mark.parametrize("level", ["low", "medium", "high"])
def test_datacenter_is_more_price_sensitive_than_a_small_box(curve, level):
    home = curve_params(curve, level, "home")
    datacenter = curve_params(curve, level, "datacenter")
    rack = curve_params(curve, level, "liquid_cooled_rack")
    # At the reference reserve both bands can still be near 1. Above it, the
    # datacenter curve accepts weakly less.
    for price in (1.25, 1.5, 2.0):
        assert accept_probability(price, datacenter) <= accept_probability(price, home) + 1e-12
        assert accept_probability(price, rack) == pytest.approx(accept_probability(price, datacenter))
    assert accept_probability(1.5, datacenter) < accept_probability(1.5, home)


@pytest.mark.parametrize("curve", ["logistic", "constant"])
def test_willingness_draw_rises_with_the_quantile(curve):
    params = curve_params(curve, "medium", "datacenter")
    draws = [willingness_multiple(q, params) for q in (0.05, 0.2, 0.5, 0.8, 0.95)]
    assert all(draws[i] <= draws[i + 1] + 1e-12 for i in range(len(draws) - 1))


def test_fixed_mode_does_not_respond_to_price():
    for price in PRICES:
        assert price_response(
            price, mode="fixed", curve="logistic", level="high", site_type="datacenter"
        ) == 1.0


def test_elastic_response_matches_the_accept_curve():
    factor = price_response(1.5, mode="elastic", curve="constant", level="high", site_type="datacenter")
    assert factor == pytest.approx(accept_probability(1.5, curve_params("constant", "high", "datacenter")))
    assert factor < price_response(1.0, mode="elastic", curve="constant", level="high", site_type="datacenter")
