"""YAML loading and light validation for scenario and sweep configs."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml


def configured_path(root: Path, value: str) -> Path:
    """Resolve a path from a scenario file within its designated directory."""
    root = root.resolve()
    resolved = (root / value).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Configured path must stay within {root}")
    return resolved


def load_yaml(path: Path) -> dict:
    with path.open() as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} did not contain a mapping")
    return data


def load_config(path: str | Path) -> dict:
    """Load a scenario file and inline the hardware-class catalog."""
    path = Path(path)
    cfg = load_yaml(path)
    classes_file = cfg.get("classes_file")
    if classes_file:
        cpath = configured_path(path.parent, classes_file)
        cfg["catalog"] = load_yaml(cpath)
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    market = cfg["market"]
    controller = cfg["controller"]
    if int(cfg["days"]) < 1:
        raise ValueError("days must be >= 1")
    round_minutes = int(market["round_minutes"])
    if round_minutes <= 0 or 60 % round_minutes != 0:
        raise ValueError("round_minutes must be a positive divisor of 60")
    target = float(controller["target_util"])
    if not 0 < target < 1:
        raise ValueError("controller.target_util must be in (0, 1)")
    if float(controller["delta"]) < 0:
        raise ValueError("controller.delta must be >= 0")
    share_cap = market.get("share_cap")
    if share_cap is not None and not 0 < float(share_cap) <= 1:
        raise ValueError("share_cap must be in (0, 1] or null")
    tip_cap = market.get("tip_cap")
    if tip_cap is not None and float(tip_cap) < 0:
        raise ValueError("tip_cap must be >= 0 or null (null means uncapped)")
    if int(market["thin_pool_hosts"]) < 1:
        raise ValueError("thin_pool_hosts (N) must be >= 1")
    if int(market["max_passes"]) < 1:
        raise ValueError("max_passes must be >= 1")
    boost = float(market.get("floor_boost", 1.0))
    if boost <= 0:
        raise ValueError("market.floor_boost must be positive")
    for class_id, value in (market.get("floor_boost_by_class") or {}).items():
        if float(value) <= 0:
            raise ValueError(f"floor_boost for {class_id} must be positive")
    boost_mode = str(market.get("floor_boost_mode", "static"))
    if boost_mode not in {"static", "conditional"}:
        raise ValueError("floor_boost_mode must be static or conditional")
    if boost_mode == "conditional":
        if boost < 1:
            raise ValueError("conditional floor_boost (b_max) must be >= 1")
        for class_id, value in (market.get("floor_boost_by_class") or {}).items():
            if float(value) < 1:
                raise ValueError(f"conditional floor_boost for {class_id} must be >= 1")
        u_low = float(market.get("boost_u_low", 0.35))
        u_high = float(market.get("boost_u_high", 0.55))
        if u_low < 0 or u_high < u_low:
            raise ValueError("boost band must satisfy 0 <= boost_u_low <= boost_u_high")
        if "boost_window_rounds" in market and int(market["boost_window_rounds"]) < 1:
            raise ValueError("boost_window_rounds must be >= 1")
        if float(market.get("boost_window_hours", 24)) <= 0:
            raise ValueError("boost_window_hours must be positive")
        if float(market.get("boost_hysteresis", 0.03)) < 0:
            raise ValueError("boost_hysteresis must be >= 0")
        smooth = float(market.get("boost_smooth", 1.0))
        if not 0 < smooth <= 1:
            raise ValueError("boost_smooth must be in (0, 1]")
    renters = cfg.get("renters") or {}
    mode = str(renters.get("demand_mode", "fixed"))
    if mode not in {"fixed", "elastic"}:
        raise ValueError("renters.demand_mode must be 'fixed' or 'elastic'")
    if mode == "elastic":
        level = str(renters.get("elasticity", "medium"))
        if level not in {"low", "medium", "high"}:
            raise ValueError("renters.elasticity must be low, medium, or high")
        curve = str(renters.get("elasticity_curve", "logistic"))
        if curve not in {"logistic", "constant"}:
            raise ValueError("renters.elasticity_curve must be logistic or constant")
    basis = str(renters.get("load_basis", "rt_slice"))
    if basis not in {"rt_slice", "expected_rt", "offered"}:
        raise ValueError("renters.load_basis must be rt_slice, expected_rt, or offered")
    if "catalog" not in cfg:
        raise ValueError("config is missing a class catalog (classes_file)")


def deep_set(cfg: dict, dotted: str, value) -> None:
    cursor = cfg
    keys = dotted.split(".")
    for key in keys[:-1]:
        cursor = cursor[key]
    cursor[keys[-1]] = value


def with_overrides(cfg: dict, overrides: dict[str, object]) -> dict:
    out = deepcopy(cfg)
    for path, value in overrides.items():
        deep_set(out, path, value)
    validate_config(out)
    return out
