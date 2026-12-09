"""Floor and reserve against the pricing memo's worked table."""

import pytest

from market_sim.floor import (
    cash_checkout_minimum,
    clamp_utilization,
    depreciation_per_hour,
    floor_per_hour,
    reserve_per_hour,
)

# Published rounded figures from pricing-floor-and-bidding-2026-09-25.md §2.
# (capex, kW, tariff, overhead, floor, hardware-lease reserve)
PUBLISHED = [
    ("jetson", 1999, 0.070, 0.1834, 1.05, 0.166, 0.180),
    ("seeed", 1502.99, 0.050, 0.1834, 1.05, 0.124, 0.135),
    ("rtx", 4500, 0.80, 0.1834, 1.05, 0.497, 0.540),
    ("ryzen", 3449, 0.16, 0.1834, 1.05, 0.293, 0.319),
    ("mac", 1799, 0.14, 0.1834, 1.05, 0.164, 0.178),
    ("h100", 35625, 1.275, 0.1419, 1.3, 2.95, 3.20),
    ("b200", 64375, 1.788, 0.1419, 1.3, 5.23, 5.68),
    ("gb200", 3_000_000, 130, 0.1419, 1.2, 250.45, 272.23),
]


@pytest.mark.parametrize("row", PUBLISHED, ids=[row[0] for row in PUBLISHED])
def test_published_floor_and_reserve(row):
    _name, capex, kw, tariff, overhead, published_floor, published_reserve = row
    floor = floor_per_hour(kw, tariff, overhead, capex, 0.0, 0.50, 0.0)
    reserve = reserve_per_hour(floor, 0.08)
    assert floor == pytest.approx(published_floor, abs=0.015)
    assert reserve == pytest.approx(published_reserve, abs=0.015)
    # Gross-up, not floor × 1.08. Open question 14 in the memo; the formula
    # in §1 is the gross-up, and that is what this package implements.
    assert reserve == pytest.approx(floor / 0.92)


def test_utilization_band_changes_depreciation():
    low = depreciation_per_hour(1999, 0, 0.30)
    mid = depreciation_per_hour(1999, 0, 0.50)
    high = depreciation_per_hour(1999, 0, 0.70)
    assert low > mid > high
    # 30% vs 70% is about 7/3.
    assert low / high == pytest.approx(0.70 / 0.30)


def test_utilization_is_clamped_to_the_band():
    assert clamp_utilization(0.10) == 0.30
    assert clamp_utilization(0.90) == 0.70
    assert clamp_utilization(0.50) == 0.50
    clamped = depreciation_per_hour(1000, 0, 0.10, clamp=True)
    at_floor = depreciation_per_hour(1000, 0, 0.30, clamp=True)
    assert clamped == pytest.approx(at_floor)


def test_full_model_take_is_higher_reserve():
    floor = floor_per_hour(0.07, 0.1834, 1.05, 1999, 0, 0.5, 0)
    assert reserve_per_hour(floor, 0.12) > reserve_per_hour(floor, 0.08)


def test_cash_checkout_gross_up():
    total = cash_checkout_minimum(10, 0.18)
    assert total == pytest.approx((10 * 0.18 + 0.30) / (1 - 0.029))
    assert total > 10 * 0.18
