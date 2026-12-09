"""End-to-end checks on a short synthetic run."""

from pathlib import Path

from market_sim.config import load_config
from market_sim.report import render_run_report, write_run_outputs
from market_sim.simulate import run_scenario

TINY = Path(__file__).resolve().parents[1] / "configs" / "tiny.yaml"
BASELINE = Path(__file__).resolve().parents[1] / "configs" / "baseline.yaml"


def test_configs_load():
    tiny = load_config(TINY)
    baseline = load_config(BASELINE)
    assert tiny["seed"] == 7
    assert baseline["controller"]["delta"] == 0.025
    assert baseline["controller"]["kappa"] == 3.0
    assert baseline["controller"]["lambda_cap"] == 1.5
    assert len(baseline["catalog"]["classes"]) == 8


def test_short_run_holds_invariants(tmp_path):
    cfg = load_config(TINY)
    result = run_scenario(cfg)
    assert result.violations == []
    assert result.metrics["arrival_mismatches"] == 0
    assert result.metrics["arrival_checks"] > 0
    assert result.metrics["min_token_revenue_minus_floor"] >= -1e-8
    assert result.metrics["clearing_cap_hits"] == 0
    rounds = result.rounds
    assert not rounds.empty
    assert (rounds["base"] + 1e-8 >= rounds["reserve"]).all()
    assert (rounds["base"] <= rounds["cap"] + 1e-6).all()
    thin = rounds[rounds["thin"]]
    assert not thin.empty
    assert (thin["base"] - thin["reserve"]).abs().max() < 1e-8
    # Sold host net covers the floor. Offered hours can sit below it.
    assert result.metrics["host_net_per_sold_vs_floor"] >= 1.0 - 1e-6
    text = render_run_report(result)
    assert "SIMULATED" in text
    assert "not measured" in text
    write_run_outputs(result, tmp_path)
    assert (tmp_path / "rounds.csv").exists()
    assert (tmp_path / "base_and_utilization.png").exists()
    assert (tmp_path / "report.md").exists()
