"""Price response of synthetic renter demand.

Two modes:

- ``fixed`` — participation and max prices ignore the posted price, apart
  from the pain thresholds the order module already applies. This is the
  original generator.
- ``elastic`` — each renter draws a willingness from a curve. A higher posted
  price (relative to the unboosted reference reserve) is weakly less likely
  to be acceptable. Datacenter and liquid-cooled classes are steeper than
  home and workstation classes at the same named level.

Curves:

- ``logistic`` — willingness / reference reserve is logistic with a midpoint
  and a steepness. Accept probability at multiple ``x`` is
  ``1 / (1 + exp(k (x − m)))``.
- ``constant`` — constant-elasticity tail above the reference reserve.
  Accept probability is ``1`` at or below the reference and ``x^ε`` above it
  (``ε < 0``). That is a Pareto willingness with minimum at the reference.

Willingness is anchored to the reserve at ``floor_boost = 1``, not to the
boosted reserve. A static boost therefore prices out renters whose dollar
willingness sits between the cost reserve and the boosted reserve. Fixed
mode still scales max prices with the reserve actually posted.
"""

from __future__ import annotations

import math

CURVES = ("logistic", "constant")
LEVELS = ("low", "medium", "high")
DATACENTER_SITES = frozenset({"datacenter", "liquid_cooled_rack"})

# Steeper / more negative ⇒ more price-sensitive. Datacenter rows are
# strictly more sensitive than home rows at the same named level.
_LOGISTIC = {
    "low": {
        "home": {"midpoint": 2.60, "steepness": 0.80},
        "datacenter": {"midpoint": 2.00, "steepness": 1.40},
    },
    "medium": {
        "home": {"midpoint": 2.20, "steepness": 1.10},
        "datacenter": {"midpoint": 1.65, "steepness": 2.20},
    },
    "high": {
        "home": {"midpoint": 1.85, "steepness": 1.60},
        "datacenter": {"midpoint": 1.35, "steepness": 3.00},
    },
}

_CONSTANT = {
    "low": {"home": {"epsilon": -0.35}, "datacenter": {"epsilon": -0.70}},
    "medium": {"home": {"epsilon": -0.60}, "datacenter": {"epsilon": -1.10}},
    "high": {"home": {"epsilon": -1.00}, "datacenter": {"epsilon": -1.80}},
}


def sensitivity_band(site_type: str) -> str:
    """Datacenter and liquid-cooled racks share the more elastic band."""
    if site_type in DATACENTER_SITES:
        return "datacenter"
    return "home"


def curve_params(curve: str, level: str, site_type: str) -> dict:
    if curve not in CURVES:
        raise ValueError(f"elasticity_curve must be one of {CURVES}")
    if level not in LEVELS:
        raise ValueError(f"elasticity must be one of {LEVELS}")
    band = sensitivity_band(site_type)
    if curve == "logistic":
        params = dict(_LOGISTIC[level][band])
    else:
        params = dict(_CONSTANT[level][band])
    params["curve"] = curve
    params["level"] = level
    params["band"] = band
    return params


def accept_probability(price_over_reference: float, params: dict) -> float:
    """Share of the willingness distribution that still accepts ``price``.

    Non-increasing in ``price_over_reference`` for every preset.
    """
    x = float(price_over_reference)
    if x < 0:
        raise ValueError("price_over_reference must be non-negative")
    if params["curve"] == "constant":
        epsilon = float(params["epsilon"])
        if epsilon >= 0:
            raise ValueError("constant-elasticity epsilon must be negative")
        if x <= 1.0:
            return 1.0
        return float(x ** epsilon)
    midpoint = float(params["midpoint"])
    steepness = float(params["steepness"])
    if steepness <= 0:
        raise ValueError("logistic steepness must be positive")
    return 1.0 / (1.0 + math.exp(steepness * (x - midpoint)))


def willingness_multiple(quantile: float, params: dict, *, cap: float = 20.0) -> float:
    """Inverse CDF of willingness / reference reserve.

    ``quantile`` is in (0, 1). Larger quantiles draw a higher multiple.
    The cap keeps a single draw from dominating a pool; it sits far above
    the prices the controller can post under the default corridor.
    """
    q = min(1.0 - 1e-12, max(1e-12, float(quantile)))
    if params["curve"] == "constant":
        epsilon = float(params["epsilon"])
        # Pareto with xmin = 1 and shape −ε: x = (1 − F)^(1/ε).
        multiple = (1.0 - q) ** (1.0 / epsilon)
    else:
        midpoint = float(params["midpoint"])
        steepness = float(params["steepness"])
        multiple = midpoint + math.log(q / (1.0 - q)) / steepness
    if cap <= 0:
        raise ValueError("willingness cap must be positive")
    return float(min(cap, max(0.0, multiple)))


def price_response(
    price_over_reference: float,
    *,
    mode: str,
    curve: str,
    level: str,
    site_type: str,
) -> float:
    """Participation factor in ``[0, 1]``. Fixed mode is identically 1."""
    if mode == "fixed":
        return 1.0
    if mode != "elastic":
        raise ValueError("demand_mode must be 'fixed' or 'elastic'")
    params = curve_params(curve, level, site_type)
    return accept_probability(price_over_reference, params)
