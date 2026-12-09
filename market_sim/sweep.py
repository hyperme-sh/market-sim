"""Parameter sweeps.

The default grid is one-at-a-time, the bid-process memo's tuning list.
``mode: cross`` runs the Cartesian product of the listed axes (floor boost
× elasticity, or the tighter-cap shock grid).
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pandas as pd

from market_sim.config import load_config, load_yaml, with_overrides
from market_sim.simulate import run_scenario

METRIC_COLUMNS = [
    "vol_steady_log_return",
    "vol_all_log_return",
    "vol_hourly_log_return",
    "base_autocorr_lag1",
    "mean_utilization",
    "util_mae",
    "frac_within_0.10_of_target",
    "frac_rationed",
    "fallback_moves_per_round",
    "da_rung_loss_frac",
    "da_rung_loss_frac_after",
    "da_downshift_frac",
    "da_downshift_frac_after",
    "da_upgrade_gains",
    "identical_pay_dispersion",
    "mean_max_org_share",
    "frac_scarce_above_share_cap",
    "arrival_mismatches",
    "host_net_per_sold_vs_floor",
    "host_net_per_offered_vs_floor",
    "renter_surplus",
    "priced_out_share",
    "mean_applied_boost",
    "price_swing",
    "boost_swing",
    "boost_reversals",
    "boost_settle_hours",
    "shock_overshoot",
    "shock_peak_multiple",
    "shock_settle_rounds",
    "shock_settle_hours",
    "min_token_revenue_minus_floor",
    "violations",
    "clearing_cap_hits",
]


def load_sweep(path: str | Path) -> tuple[dict, dict]:
    path = Path(path)
    spec = load_yaml(path)
    spec["_sweep_dir"] = str(path.parent)
    base_file = Path(spec["base_config"])
    if not base_file.is_absolute():
        base_file = path.parent / base_file
    base = load_config(base_file)
    if "horizon_days" in spec:
        base["days"] = int(spec["horizon_days"])
    return spec, base


def iter_variants(spec: dict, base: dict) -> list[tuple[str, dict]]:
    """Baseline plus one run per non-baseline value, or a crossed grid."""
    if spec.get("books") or spec.get("comparisons"):
        return _book_variants(spec, base)
    if str(spec.get("mode", "one_at_a_time")) == "cross":
        return _cross_variants(spec, base)
    variants = [("baseline", base)]
    for axis in spec["parameters"]:
        path = str(axis["path"])
        current = _lookup(base, path)
        for value in axis["values"]:
            if value == current:
                continue
            name = f"{path}={value}"
            variants.append((name, with_overrides(base, {path: value})))
    return variants


def _cross_variants(spec: dict, base: dict) -> list[tuple[str, dict]]:
    axes = list(spec.get("axes") or spec.get("parameters") or [])
    combos: list[tuple[tuple[str, object], ...]] = [()]
    for axis in axes:
        path = str(axis["path"])
        combos = [prev + ((path, value),) for prev in combos for value in axis["values"]]
    fixed = dict(spec.get("overrides") or {})
    variants = []
    for combo in combos:
        overrides = {path: value for path, value in combo}
        overrides.update(fixed)
        name = ", ".join(f"{path.split('.')[-1]}={value}" for path, value in combo)
        variants.append((name, with_overrides(base, overrides)))
    return variants


def run_sweep(spec: dict, base: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    class_rows = []
    for name, cfg in iter_variants(spec, base):
        cfg = deepcopy(cfg)
        cfg["label"] = name
        print(f"sweep: {name}", flush=True)
        result = run_scenario(cfg)
        row = {"name": name}
        row["book"] = cfg.get("_book", "")
        row["delta"] = cfg["controller"]["delta"]
        row["target_util"] = cfg["controller"]["target_util"]
        row["day_ahead_share"] = cfg["market"]["day_ahead_share"]
        row["tip_cap"] = cfg["market"]["tip_cap"]
        row["round_minutes"] = cfg["market"]["round_minutes"]
        row["thin_pool_hosts"] = cfg["market"]["thin_pool_hosts"]
        row["floor_boost"] = cfg["market"].get("floor_boost", 1.0)
        row["floor_boost_mode"] = cfg["market"].get("floor_boost_mode", "static")
        row["boost_u_low"] = cfg["market"].get("boost_u_low", float("nan"))
        row["boost_u_high"] = cfg["market"].get("boost_u_high", float("nan"))
        row["kappa"] = cfg["controller"].get("kappa")
        row["lambda_cap"] = cfg["controller"].get("lambda_cap")
        row["elasticity"] = cfg["renters"].get("elasticity", "")
        row["demand_mode"] = cfg["renters"].get("demand_mode", "fixed")
        row["shock_pool"] = result.metrics.get("shock_pool", "")
        for column in METRIC_COLUMNS:
            row[column] = result.metrics.get(column)
        rows.append(row)
        if result.class_metrics is not None and not result.class_metrics.empty:
            for _, class_row in result.class_metrics.iterrows():
                class_rows.append(
                    {
                        "name": name,
                        "book": row["book"],
                        "floor_boost": row["floor_boost"],
                        "floor_boost_mode": row["floor_boost_mode"],
                        "boost_u_low": row["boost_u_low"],
                        "boost_u_high": row["boost_u_high"],
                        "elasticity": row["elasticity"],
                        "delta": row["delta"],
                        "kappa": row["kappa"],
                        "lambda_cap": row["lambda_cap"],
                        "class_id": class_row["class_id"],
                        "mean_utilization": class_row["mean_utilization"],
                        "mean_applied_boost": class_row.get("mean_applied_boost"),
                        "host_net_per_sold_vs_floor": class_row["host_net_per_sold_vs_floor"],
                        "host_net_per_offered_vs_floor": class_row["host_net_per_offered_vs_floor"],
                        "renter_surplus": class_row["renter_surplus"],
                        "priced_out_share": class_row["priced_out_share"],
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(class_rows)


def _book_variants(spec: dict, base: dict) -> list[tuple[str, dict]]:
    """One crossed grid per book, plus any comparison grids."""
    variants: list[tuple[str, dict]] = []
    fixed = dict(spec.get("overrides") or {})
    axes = list(spec.get("axes") or [])
    for book_name, book_cfg in _load_books(spec, base):
        for name, overrides in _product(axes, fixed):
            cfg = with_overrides(book_cfg, overrides)
            cfg["_book"] = book_name
            variants.append((f"{book_name} {name}".strip(), cfg))
        for comparison in spec.get("comparisons") or []:
            comp_fixed = dict(fixed)
            comp_fixed.update(dict(comparison.get("overrides") or {}))
            comp_axes = list(comparison.get("axes") or [])
            label = str(comparison.get("name", "comparison"))
            for name, overrides in _product(comp_axes, comp_fixed):
                cfg = with_overrides(book_cfg, overrides)
                cfg["_book"] = book_name
                variants.append((f"{book_name} {label} {name}".strip(), cfg))
    return variants


def _load_books(spec: dict, base: dict) -> list[tuple[str, dict]]:
    books = spec.get("books")
    if not books:
        return [("", base)]
    root = Path(spec.get("_sweep_dir", "."))
    loaded: list[tuple[str, dict]] = []
    for book in books:
        cfg_path = Path(book["config"])
        if not cfg_path.is_absolute():
            cfg_path = root / cfg_path
        cfg = load_config(cfg_path)
        if "horizon_days" in spec:
            cfg["days"] = int(spec["horizon_days"])
        loaded.append((str(book["name"]), cfg))
    return loaded


def _product(axes: list[dict], fixed: dict) -> list[tuple[str, dict]]:
    combos: list[tuple[str, dict]] = [("", {})]
    for axis in axes:
        choices = _axis_choices(axis)
        combos = [
            (f"{prev_name} {tag}".strip(), {**prev, **over})
            for prev_name, prev in combos
            for tag, over in choices
        ]
    out: list[tuple[str, dict]] = []
    for name, overrides in combos:
        merged = dict(fixed)
        merged.update(overrides)
        out.append((name or "baseline", merged))
    return out


def _axis_choices(axis: dict) -> list[tuple[str, dict]]:
    """A normal value list, or a list of override dicts that move together."""
    if "sets" in axis:
        label = str(axis.get("id", "set"))
        choices = []
        for item in axis["sets"]:
            overrides = {str(key): value for key, value in item.items()}
            low = overrides.get("market.boost_u_low")
            high = overrides.get("market.boost_u_high")
            if low is not None and high is not None:
                tag = f"{label}={float(low):.2f}-{float(high):.2f}"
            else:
                tag = ", ".join(f"{key.split('.')[-1]}={value}" for key, value in overrides.items())
            choices.append((tag, overrides))
        return choices
    path = str(axis["path"])
    short = path.split(".")[-1]
    return [(f"{short}={value}", {path: value}) for value in axis["values"]]


def _lookup(cfg: dict, path: str):
    cursor = cfg
    for key in path.split("."):
        cursor = cursor[key]
    return cursor
