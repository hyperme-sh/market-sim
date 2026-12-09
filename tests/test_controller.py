"""Base-price controller, including the memo's illustrative step."""

import pytest

from market_sim.controller import (
    corridor_cap,
    demand_utilization,
    normalized_error,
    step_base,
    update_base,
)


def test_asymmetric_error_hits_full_step_at_both_extremes():
    assert normalized_error(0.0, 0.70) == pytest.approx(-1.0)
    assert normalized_error(1.0, 0.70) == pytest.approx(1.0)
    assert normalized_error(0.70, 0.70) == pytest.approx(0.0)


def test_illustrative_round_steps():
    # pricing-bid-process §7. H: D=5, S=4. L: D=4, S=6. δ=0.10, U*=0.70.
    u_h = demand_utilization(5, 4)
    u_l = demand_utilization(4, 6)
    assert u_h == 1
    next_h = step_base(1.00, u_h, 0.70, 0.10, reserve=0.01, cap=10)
    next_l = step_base(0.40, u_l, 0.70, 0.10, reserve=0.01, cap=10)
    assert next_h == pytest.approx(1.10)
    # The memo rounds U to 0.67 and prints ≈ $0.398. Exact 4/6 is used here.
    expected_l = 0.40 * (1 + 0.10 * ((4 / 6 - 0.70) / 0.70))
    assert next_l == pytest.approx(expected_l)
    assert next_l == pytest.approx(0.3981, abs=1e-3)


def test_base_never_crosses_reserve_or_cap():
    base = 1.0
    reserve = 1.0
    cap = 4.0
    for _ in range(40):
        base = step_base(base, 1.0, 0.70, 0.10, reserve, cap)
        assert reserve - 1e-12 <= base <= cap + 1e-12
    assert base == pytest.approx(cap)


def test_empty_demand_walks_down_toward_reserve():
    base = step_base(2.0, 0.0, 0.70, 0.10, reserve=1.0, cap=8.0)
    assert base == pytest.approx(1.8)
    base = 1.05
    for _ in range(30):
        base = step_base(base, 0.0, 0.70, 0.10, reserve=1.0, cap=8.0)
    assert base == pytest.approx(1.0)


def test_corridor_uses_day_ahead_median_when_higher():
    # κ=4, reserve=1 → 4. Median day-ahead 3, λ=2 → 6. Cap is 6.
    assert corridor_cap(1.0, [2.0, 3.0, 4.0], kappa=4, lambda_cap=2) == pytest.approx(6.0)
    # No day-ahead history: cap is κ × reserve.
    assert corridor_cap(1.0, [], kappa=4, lambda_cap=2) == pytest.approx(4.0)


def test_thin_pool_pins_base_at_reserve():
    new_base, _util, updated = update_base(
        5.0,
        demand=10,
        supply=2,
        n_hosts=2,
        target=0.70,
        delta=0.10,
        reserve=1.5,
        cap=20,
        thin_pool_hosts=3,
    )
    assert new_base == pytest.approx(1.5)
    assert updated is False


def test_zero_supply_does_not_invent_a_signal():
    new_base, util, updated = update_base(
        2.0,
        demand=0,
        supply=0,
        n_hosts=5,
        target=0.70,
        delta=0.10,
        reserve=1.0,
        cap=8,
        thin_pool_hosts=3,
    )
    assert new_base == pytest.approx(2.0)
    assert util == 0
    assert updated is False
