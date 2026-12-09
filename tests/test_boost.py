"""Floor boost: formula, class override, and clearing never under the boosted reserve."""

from pathlib import Path

import pytest

from market_sim.config import load_config, with_overrides
from market_sim.floor import (
    HardwareClass,
    depreciation_per_hour,
    energy_per_hour,
    equivalent_depreciation_utilization,
    floor_per_hour,
    reserve_per_hour,
)
from market_sim.scenario import resolve_floor_boost
from market_sim.simulate import run_scenario

TINY = Path(__file__).resolve().parents[1] / "configs" / "tiny.yaml"


def test_boost_is_applied_before_the_take_gross_up():
    floor = 2.0
    boosted = reserve_per_hour(floor, 0.08, 1.5)
    assert boosted == pytest.approx(floor * 1.5 / 0.92)
    assert boosted > reserve_per_hour(floor, 0.08)


def test_boost_near_depreciation_utilization_when_depreciation_dominates():
    # H100-shaped inputs from the memo table. Depreciation is most of the floor.
    capex, kw, tariff, overhead = 35625, 1.275, 0.1419, 1.3
    u = 0.50
    boost = 1.5
    plain = floor_per_hour(kw, tariff, overhead, capex, 0.0, u, 0.0)
    scaled = plain * boost
    at_u_over_b = floor_per_hour(
        kw, tariff, overhead, capex, 0.0, equivalent_depreciation_utilization(u, boost), 0.0
    )
    assert equivalent_depreciation_utilization(u, boost) == pytest.approx(u / boost)
    # Energy does not scale, so the floors are close rather than identical.
    assert scaled == pytest.approx(at_u_over_b, rel=0.05)
    energy = energy_per_hour(kw, tariff, overhead)
    depr = depreciation_per_hour(capex, 0.0, u)
    assert depr > energy * 5


def test_class_boost_overrides_the_global_value():
    bare = HardwareClass("h100", "H100", 1000, 1.0, 0.1, 1.0, "datacenter")
    on_class = HardwareClass("h100", "H100", 1000, 1.0, 0.1, 1.0, "datacenter", floor_boost=1.25)
    assert resolve_floor_boost({"market": {"floor_boost": 1.5}}, "h100", bare) == 1.5
    assert resolve_floor_boost({"market": {"floor_boost": 1.5}}, "h100", on_class) == 1.25
    cfg = {"market": {"floor_boost": 1.5, "floor_boost_by_class": {"h100": 1.1}}}
    assert resolve_floor_boost(cfg, "h100", on_class) == 1.1


def test_run_never_clears_or_steps_below_the_boosted_reserve():
    cfg = with_overrides(load_config(TINY), {"market.floor_boost": 1.5})
    result = run_scenario(cfg)
    assert result.violations == []
    rounds = result.rounds
    assert (rounds["reserve"] - rounds["floor"] * 1.5 / 0.92).abs().max() < 1e-8
    assert (rounds["base"] + 1e-8 >= rounds["reserve"]).all()
    assert (rounds["base"] <= rounds["cap"] + 1e-6).all()
    sold = result.day_ahead
    assert (sold["price"] + 1e-8 >= sold["reserve"]).all()
    assert result.metrics["host_net_per_sold_vs_floor"] >= 1.5 - 1e-6
