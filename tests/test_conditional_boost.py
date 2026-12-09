"""Conditional floor boost: boundaries, the linear fade, and the static case."""

import math
from pathlib import Path

import pytest

from market_sim.config import load_config, with_overrides
from market_sim.floor import HardwareClass, conditional_floor_boost
from market_sim.scenario import resolve_boost_schedule
from market_sim.simulate import run_scenario

TINY = Path(__file__).resolve().parents[1] / "configs" / "tiny.yaml"


def test_plateaus_and_linear_fade():
    assert conditional_floor_boost(0.20, 1.5, 0.35, 0.55) == 1.5
    assert conditional_floor_boost(0.35, 1.5, 0.35, 0.55) == 1.5
    assert conditional_floor_boost(0.55, 1.5, 0.35, 0.55) == 1.0
    assert conditional_floor_boost(0.90, 1.5, 0.35, 0.55) == 1.0
    # Midpoint of [0.35, 0.55] is halfway from b_max to 1.
    assert conditional_floor_boost(0.45, 1.5, 0.35, 0.55) == pytest.approx(1.25)


def test_fade_is_weakly_decreasing_when_boost_exceeds_one():
    grid = [i / 100 for i in range(0, 101)]
    values = [conditional_floor_boost(u, 1.5, 0.35, 0.55) for u in grid]
    assert values == sorted(values, reverse=True)
    assert min(values) == 1.0
    assert max(values) == 1.5


def test_infinite_thresholds_match_a_static_boost():
    for utilization in (0.0, 0.4, 0.9, 2.0):
        assert conditional_floor_boost(utilization, 1.5, math.inf, math.inf) == 1.5


def test_wide_band_above_any_utilization_stays_at_b_max():
    assert conditional_floor_boost(1.0, 1.5, 10.0, 10.0) == 1.5


def test_rising_hysteresis_delays_the_fade():
    plain = conditional_floor_boost(0.37, 1.5, 0.35, 0.55, hysteresis=0.03, direction=0)
    rising = conditional_floor_boost(0.37, 1.5, 0.35, 0.55, hysteresis=0.03, direction=1)
    assert rising == 1.5
    assert plain < 1.5
    assert plain > 1.0


def test_static_mode_reports_infinite_thresholds():
    hw = HardwareClass("h100", "H100", 1000, 1.0, 0.1, 1.0, "datacenter")
    mode, b_max, u_low, u_high = resolve_boost_schedule(
        {"market": {"floor_boost": 1.5, "floor_boost_mode": "static"}},
        "h100",
        hw,
    )
    assert mode == "static"
    assert b_max == 1.5
    assert math.isinf(u_low) and math.isinf(u_high)


def test_class_band_overrides_the_global_band():
    hw = HardwareClass(
        "h100",
        "H100",
        1000,
        1.0,
        0.1,
        1.0,
        "datacenter",
        boost_u_low=0.20,
        boost_u_high=0.40,
    )
    cfg = {
        "market": {
            "floor_boost": 1.4,
            "floor_boost_mode": "conditional",
            "boost_u_low": 0.35,
            "boost_u_high": 0.55,
            "boost_u_low_by_class": {"h100": 0.10},
            "boost_u_high_by_class": {"h100": 0.30},
        }
    }
    mode, b_max, u_low, u_high = resolve_boost_schedule(cfg, "h100", hw)
    assert mode == "conditional"
    assert b_max == 1.4
    # Scenario map beats the catalog, which beats the global band.
    assert u_low == 0.10
    assert u_high == 0.30


def test_static_run_matches_a_conditional_band_that_never_fades():
    static_cfg = with_overrides(
        load_config(TINY),
        {"market.floor_boost": 1.5, "market.floor_boost_mode": "static"},
    )
    always_cfg = with_overrides(
        load_config(TINY),
        {
            "market.floor_boost": 1.5,
            "market.floor_boost_mode": "conditional",
            "market.boost_u_low": 10.0,
            "market.boost_u_high": 10.0,
            "market.boost_on_thin_supply": False,
        },
    )
    static = run_scenario(static_cfg)
    always = run_scenario(always_cfg)
    assert static.violations == []
    assert always.violations == []
    left = static.rounds.sort_values(["round", "pool"]).reset_index(drop=True)
    right = always.rounds.sort_values(["round", "pool"]).reset_index(drop=True)
    assert (left["base"] - right["base"]).abs().max() < 1e-8
    assert (left["reserve"] - right["reserve"]).abs().max() < 1e-8
    expected = left["floor"] * 1.5 / 0.92
    assert (left["reserve"] - expected).abs().max() < 1e-6
    assert (left["base"] + 1e-8 >= left["reserve"]).all()


def test_thin_supply_keeps_b_max_while_a_busy_pool_fades():
    cfg = with_overrides(
        load_config(TINY),
        {
            "market.floor_boost": 1.5,
            "market.floor_boost_mode": "conditional",
            "market.boost_u_low": 0.0,
            "market.boost_u_high": 0.0,
            "market.boost_window_rounds": 4,
            "market.boost_hysteresis": 0.0,
            "market.boost_on_thin_supply": True,
        },
    )
    result = run_scenario(cfg)
    rounds = result.rounds
    h100 = rounds[rounds["class_id"] == "h100_80gb"].sort_values("round")
    rtx = rounds[rounds["class_id"] == "rtx_5090"]
    assert (rtx["applied_boost"] - 1.5).abs().max() < 1e-8
    assert h100["applied_boost"].iloc[0] == pytest.approx(1.5)
    assert h100["applied_boost"].min() == pytest.approx(1.0)
    assert (rounds["base"] + 1e-8 >= rounds["reserve"]).all()
    assert rounds["applied_boost"].min() >= 1.0 - 1e-8
    assert rounds["applied_boost"].max() <= 1.5 + 1e-8
