"""Synthetic hosts, renters, and the world they trade in.

Population rules follow the simulation plan in
pricing-bid-process-2026-09-25.md §7: diurnal arrivals, correlated shocks,
herds that share a threshold, thin pools, and host entry/exit against the
floor. Every draw comes from the scenario seed.

Demand quantities are calibrated so expected real-time load is near the
configured target. ``load_basis`` chooses whether that target is the nominal
real-time slice, that slice plus a residual of unsold day-ahead, or every
host-hour. Elastic mode grosses the target up by the share of willingness
draws that can pay the unboosted reserve. The calibration is a scenario
choice so the controller has something to track; it is not a memo parameter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from market_sim.demand import accept_probability, curve_params, willingness_multiple
from market_sim.floor import (
    TAKE_CERTIFIED_FULL_MODEL,
    HardwareClass,
    hardware_class_from_dict,
    reserve_per_hour,
)
from market_sim.orders import PainState, Rung

TIER_RANK = {"any": 0, "bronze": 1, "silver": 2, "gold": 3}
PUBLIC_POOL = "public_fallback"


@dataclass
class PoolState:
    pool_id: str
    class_id: str
    region: str
    floor: float
    floor_boost: float
    boosted_floor: float
    reference_reserve: float
    reserve: float
    full_model_reserve: float
    base: float
    ema: float
    n_hosts: int
    da_prices: list[float] = field(default_factory=list)
    below_floor_days: int = 0
    day_offered: float = 0.0
    day_net: float = 0.0
    day_sold: float = 0.0
    offered_box_hours: float = 0.0
    net_revenue: float = 0.0
    sold_box_hours: float = 0.0
    entries: int = 0
    exits: int = 0
    # b_max lives in floor_boost. applied_boost is what the reserve uses now.
    applied_boost: float = 1.0
    boost_u_low: float = math.inf
    boost_u_high: float = math.inf
    boost_mode: str = "static"
    boost_window: int = 8
    util_history: list[float] = field(default_factory=list)
    util_trail: float | None = None
    boost_direction: int = 0


@dataclass
class RenterAgent:
    agent_id: str
    org_id: str
    region: str
    rungs: tuple[Rung, ...]
    rt_quantity: float
    da_quantity: float
    tip: float
    tier_rank: int
    does_rt: bool
    does_da: bool
    herd: bool
    top_class: str
    p_base: float
    cohort: str
    pain: PainState
    whale: bool = False


@dataclass
class World:
    cfg: dict
    rng: np.random.Generator
    classes: dict[str, HardwareClass]
    pools: dict[str, PoolState]
    renters: list[RenterAgent]
    public_price: float | None
    take: float
    hours_total: int
    rounds_per_hour: int
    hours_per_round: float


def pool_id(class_id: str, region: str) -> str:
    return f"{class_id}:{region}"


def resolve_floor_boost(cfg: dict, class_id: str, hw: HardwareClass) -> float:
    """Global boost, then the class catalog, then a scenario per-class map.

    The scenario map is how a sweep overrides one class without editing the
    catalog. Every value has to be positive.
    """
    boost = float(cfg.get("market", {}).get("floor_boost", 1.0))
    if hw.floor_boost is not None:
        boost = float(hw.floor_boost)
    by_class = (cfg.get("market") or {}).get("floor_boost_by_class") or {}
    if class_id in by_class:
        boost = float(by_class[class_id])
    if boost <= 0:
        raise ValueError(f"floor_boost for {class_id} must be positive")
    return boost


def resolve_boost_schedule(cfg: dict, class_id: str, hw: HardwareClass) -> tuple[str, float, float, float]:
    """Return ``(mode, b_max, u_low, u_high)`` for one class.

    Global values, then the class catalog, then ``market.*_by_class``.
    Static mode ignores the utilization band. Infinite thresholds are the
    same schedule as a static boost.
    """
    market = cfg.get("market") or {}
    mode = str(market.get("floor_boost_mode", "static"))
    by_mode = market.get("floor_boost_mode_by_class") or {}
    if class_id in by_mode:
        mode = str(by_mode[class_id])
    if mode not in {"static", "conditional"}:
        raise ValueError("floor_boost_mode must be static or conditional")
    b_max = resolve_floor_boost(cfg, class_id, hw)
    # Missing band keys use 0.35 / 0.55. Static mode ignores them and reports
    # infinite thresholds, which is the same schedule as a constant boost.
    u_low = _band_value(market, hw, class_id, "boost_u_low", 0.35)
    u_high = _band_value(market, hw, class_id, "boost_u_high", 0.55)
    if mode == "static":
        return mode, b_max, math.inf, math.inf
    if b_max < 1:
        raise ValueError(f"conditional floor_boost for {class_id} must be >= 1")
    if u_high < u_low:
        raise ValueError(f"boost band for {class_id} is inverted")
    return mode, b_max, u_low, u_high


def _band_value(market: dict, hw: HardwareClass, class_id: str, key: str, default: float) -> float:
    value = market.get(key, default)
    catalog = getattr(hw, key, None)
    if catalog is not None:
        value = catalog
    by_class = market.get(f"{key}_by_class") or {}
    if class_id in by_class:
        value = by_class[class_id]
    if value is None:
        return default
    return float(value)


def split_hosts(n_hosts: int, day_ahead_share: float) -> tuple[int, int]:
    """Network-assigned slices. The host does not choose."""
    n_da = int(math.floor(float(day_ahead_share) * int(n_hosts) + 1e-12))
    n_da = min(max(n_da, 0), int(n_hosts))
    return n_da, int(n_hosts) - n_da


def diurnal_factor(hour_of_day: int, peak: float, amplitude: float) -> float:
    """Mean-one cosine. Amplitude is the fractional swing around 1."""
    angle = 2.0 * math.pi * ((hour_of_day - peak) / 24.0)
    return max(0.05, 1.0 + float(amplitude) * math.cos(angle))


def build_world(cfg: dict, rng: np.random.Generator | None = None) -> World:
    if rng is None:
        rng = np.random.default_rng(int(cfg["seed"]))
    catalog = cfg["catalog"]
    classes = {
        raw["id"]: hardware_class_from_dict(raw) for raw in catalog["classes"]
    }
    take = float(cfg["market"].get("take", catalog.get("take_hardware_lease", 0.08)))
    full_take = float(cfg.get("token", {}).get("take", TAKE_CERTIFIED_FULL_MODEL))
    active = list(cfg["active_classes"])
    regions = list(cfg["regions"])
    missing = [cid for cid in active if cid not in classes]
    if missing:
        raise ValueError(f"unknown classes: {missing}")

    pools: dict[str, PoolState] = {}
    initial = cfg["hosts"]["initial"]
    market_cfg = cfg["market"]
    round_minutes = int(market_cfg["round_minutes"])
    rounds_per_hour = 60 // round_minutes
    # One day of real-time rounds, unless the scenario sets a round count.
    # A 2-hour window tracked the diurnal dip and slammed the reserve.
    if "boost_window_rounds" in market_cfg:
        window = int(market_cfg["boost_window_rounds"])
    else:
        window = max(1, int(round(float(market_cfg.get("boost_window_hours", 24)) * rounds_per_hour)))
    for class_id in active:
        hw = classes[class_id]
        mode, b_max, u_low, u_high = resolve_boost_schedule(cfg, class_id, hw)
        floor = hw.floor()
        # Cold start treats the pool as empty, so a conditional boost begins
        # at b_max and fades only after the trailing window fills with busy rounds.
        opening = b_max
        boosted = floor * opening
        reserve = reserve_per_hour(floor, take, opening)
        reference = reserve_per_hour(floor, take, 1.0)
        full_reserve = reserve_per_hour(floor, full_take, opening)
        history = [0.0] * window if mode == "conditional" else []
        for region in regions:
            n_hosts = int(initial[class_id][region])
            pid = pool_id(class_id, region)
            pools[pid] = PoolState(
                pool_id=pid,
                class_id=class_id,
                region=region,
                floor=floor,
                floor_boost=b_max,
                boosted_floor=boosted,
                reference_reserve=reference,
                reserve=reserve,
                full_model_reserve=full_reserve,
                base=reserve,
                ema=reserve,
                n_hosts=n_hosts,
                applied_boost=opening,
                boost_u_low=u_low,
                boost_u_high=u_high,
                boost_mode=mode,
                boost_window=window,
                util_history=list(history),
                util_trail=0.0 if mode == "conditional" else None,
            )

    public_cfg = cfg.get("public_fallback", {})
    public_price = None
    if public_cfg.get("enabled", False):
        public_price = float(public_cfg["price_per_hour"])

    renters = _build_renters(cfg, rng, pools, classes, public_price)
    market = cfg["market"]
    return World(
        cfg=cfg,
        rng=rng,
        classes=classes,
        pools=pools,
        renters=renters,
        public_price=public_price,
        take=take,
        hours_total=int(cfg["days"]) * 24,
        rounds_per_hour=60 // round_minutes,
        hours_per_round=round_minutes / 60.0,
    )


def _build_renters(
    cfg: dict,
    rng: np.random.Generator,
    pools: dict[str, PoolState],
    classes: dict[str, HardwareClass],
    public_price: float | None,
) -> list[RenterAgent]:
    renters_cfg = cfg["renters"]
    regions = list(cfg["regions"])
    active = list(cfg["active_classes"])
    weights = np.array([float(renters_cfg["class_weights"][c]) for c in active], dtype=float)
    weights = weights / weights.sum()
    ladder_probs = np.array(renters_cfg["ladder_probs"], dtype=float)
    ladder_probs = ladder_probs / ladder_probs.sum()
    tier_names = list(renters_cfg["tier_weights"])
    tier_w = np.array([float(renters_cfg["tier_weights"][n]) for n in tier_names], dtype=float)
    tier_w = tier_w / tier_w.sum()

    da_share = float(cfg["market"]["day_ahead_share"])
    p_base = float(renters_cfg["p_base"])
    per_region = int(renters_cfg["per_region"])
    herd_fraction = float(renters_cfg["herd_fraction"])
    pain_fraction = float(renters_cfg["pain_fraction"])
    jitter = float(renters_cfg["pain_jitter"])
    decay = float(renters_cfg["lower_rung_decay"])
    median_mult = float(renters_cfg["max_price_median_multiple"])
    sigma = float(renters_cfg["max_price_sigma"])
    herd_mult = float(renters_cfg["herd_max_multiple"])
    herd_fb = float(renters_cfg["herd_fallback_fraction_of_max"])
    da_fraction = float(renters_cfg["day_ahead_fraction"])
    rt_fraction = float(renters_cfg["realtime_fraction"])
    tip_p = float(renters_cfg["tip_probability"])
    tip_frac = float(renters_cfg["tip_fraction_of_base_guess"])
    fb_fraction = float(renters_cfg.get("public_fallback_fraction", 0.0))
    rt_target = float(renters_cfg["rt_target_load"])
    da_target = float(renters_cfg["da_target_load"])
    demand_mode = str(renters_cfg.get("demand_mode", "fixed"))
    elastic = demand_mode == "elastic"
    curve = str(renters_cfg.get("elasticity_curve", "logistic"))
    level = str(renters_cfg.get("elasticity", "medium"))

    renters: list[RenterAgent] = []
    counter = 0
    herd_multiple: dict[tuple[str, str], float] = {}

    def make(
        region: str,
        class_id: str,
        *,
        herd: bool,
        whale: bool,
        cohort: str,
        quantity_override: float | None,
        p_override: float | None,
        max_override: float | None,
        tip_override: float | None,
        ladder_n: int | None,
    ) -> RenterAgent:
        nonlocal counter
        counter += 1
        n_rungs = int(ladder_n or (1 + int(rng.choice(len(ladder_probs), p=ladder_probs))))
        rung_classes = _ladder_classes(class_id, active, pools, region, n_rungs)
        top = pools[pool_id(class_id, region)]
        # Elastic willingness is in dollars against the unboosted reserve.
        # Fixed mode keeps the original multiple of the posted (boosted) reserve.
        anchor = top.reference_reserve if elastic else top.reserve
        if max_override is not None:
            top_max = float(max_override)
        elif herd and elastic:
            key = (region, class_id)
            if key not in herd_multiple:
                site = classes[class_id].site_type
                herd_multiple[key] = willingness_multiple(
                    float(rng.random()), curve_params(curve, level, site)
                )
            top_max = herd_multiple[key] * anchor
        elif herd:
            top_max = herd_mult * top.reserve
        elif elastic:
            site = classes[class_id].site_type
            top_max = willingness_multiple(
                float(rng.random()), curve_params(curve, level, site)
            ) * anchor
        else:
            draw = float(rng.lognormal(mean=math.log(median_mult), sigma=sigma))
            top_max = top.reserve * draw
        rungs: list[Rung] = []
        for depth, cid in enumerate(rung_classes):
            pool = pools[pool_id(cid, region)]
            rung_anchor = pool.reference_reserve if elastic else pool.reserve
            if depth == 0:
                mx = top_max
            elif herd and elastic:
                mx = herd_multiple[(region, class_id)] * (decay ** depth) * rung_anchor
            elif herd:
                # Shared across the herd so a fallback lands as one lump.
                mx = pool.reserve * herd_mult
            elif elastic:
                mx = max(
                    top_max * (decay ** depth),
                    rung_anchor * float(rng.uniform(1.05, 1.45)),
                )
            else:
                mx = max(
                    top_max * (decay ** depth),
                    pool.reserve * float(rng.uniform(1.05, 1.45)),
                )
            auto_fb = None
            confirm = None
            notify = None
            stop = None
            if depth == 0 and (herd or (not whale and cohort == "" and rng.random() < pain_fraction)):
                if herd:
                    auto_fb = herd_fb * mx
                    notify = 0.60 * mx
                else:
                    j = float(rng.uniform(-jitter, jitter))
                    notify = max(pool.reserve, (0.60 + j) * mx)
                    confirm = max(notify, (0.80 + j) * mx)
                    auto_fb = max(confirm, (0.92 + j * 0.5) * mx)
                    stop = mx
            rungs.append(
                Rung(
                    pool_id=pool.pool_id,
                    max_price=mx,
                    willingness=mx,
                    auto_fallback=auto_fb,
                    confirm=confirm,
                    stop=stop,
                    notify=notify,
                )
            )
        if public_price is not None and cohort == "" and not whale and rng.random() < fb_fraction:
            rungs.append(
                Rung(
                    pool_id=PUBLIC_POOL,
                    max_price=max(public_price, top_max * 0.5),
                    willingness=max(public_price, top_max * 0.5),
                )
            )
        tier_name = str(rng.choice(tier_names, p=tier_w))
        if tip_override is not None:
            tip = tip_override
        elif rng.random() < tip_p:
            tip = tip_frac * top.reserve
        else:
            tip = 0.0
        agent = RenterAgent(
            agent_id=f"r{counter}",
            org_id=f"org-{counter}",
            region=region,
            rungs=tuple(rungs),
            rt_quantity=1.0,
            da_quantity=1.0,
            tip=tip,
            tier_rank=TIER_RANK[tier_name],
            does_rt=True if cohort == "identical" else bool(rng.random() < rt_fraction),
            does_da=False if cohort == "identical" else bool(rng.random() < da_fraction),
            herd=herd,
            top_class=class_id,
            p_base=p_base if p_override is None else float(p_override),
            cohort=cohort,
            pain=PainState(),
            whale=whale,
        )
        if quantity_override is not None:
            agent.rt_quantity = float(quantity_override)
            agent.da_quantity = float(quantity_override)
        return agent

    for region in regions:
        for _ in range(per_region):
            class_id = str(rng.choice(active, p=weights))
            herd = bool(rng.random() < herd_fraction)
            renters.append(make(region, class_id, herd=herd, whale=False, cohort="", quantity_override=None, p_override=None, max_override=None, tip_override=None, ladder_n=None))

        whale_n = int(renters_cfg.get("whale_per_region", 0))
        whale_class = str(renters_cfg.get("whale_class", active[0]))
        for _ in range(whale_n):
            pid = pool_id(whale_class, region)
            _n_da, n_rt = split_hosts(pools[pid].n_hosts, da_share)
            qty = float(renters_cfg["whale_fraction_of_supply"]) * max(1, n_rt)
            whale_anchor = pools[pid].reference_reserve if elastic else pools[pid].reserve
            renters.append(
                make(
                    region,
                    whale_class,
                    herd=False,
                    whale=True,
                    cohort="whale",
                    quantity_override=qty,
                    p_override=p_base,
                    max_override=whale_anchor * 4.0,
                    tip_override=0.10 * whale_anchor,
                    ladder_n=1,
                )
            )

    cohort_n = int(renters_cfg.get("identical_cohort", 0))
    if cohort_n:
        cohort_class = str(renters_cfg.get("identical_class", active[0]))
        cohort_region = str(renters_cfg.get("identical_region", regions[0]))
        pid = pool_id(cohort_class, cohort_region)
        cohort_anchor = pools[pid].reference_reserve if elastic else pools[pid].reserve
        shared_max = float(renters_cfg.get("identical_multiple", 2.5)) * cohort_anchor
        for _ in range(cohort_n):
            renters.append(
                make(
                    cohort_region,
                    cohort_class,
                    herd=False,
                    whale=False,
                    cohort="identical",
                    quantity_override=1.0,
                    p_override=p_base,
                    max_override=shared_max,
                    tip_override=0.0,
                    ladder_n=1,
                )
            )

    _calibrate_quantities(cfg, renters, pools, classes, da_share, p_base, rt_target, da_target)
    return renters


def _ladder_classes(
    preferred: str,
    active: list[str],
    pools: dict[str, PoolState],
    region: str,
    n_rungs: int,
) -> list[str]:
    others = [cid for cid in active if cid != preferred]
    others.sort(key=lambda cid: pools[pool_id(cid, region)].reserve)
    cheaper = [cid for cid in others if pools[pool_id(cid, region)].reserve <= pools[pool_id(preferred, region)].reserve + 1e-12]
    ordered = [preferred] + cheaper + [cid for cid in others if cid not in cheaper]
    return ordered[: max(1, n_rungs)]


def _expected_rt_slots(
    n_hosts: int,
    da_share: float,
    *,
    basis: str,
    unsold_residual: float,
) -> float:
    """Slots the real-time calibration aims at.

    ``rt_slice`` is the original generator: nominal real-time hosts only.
    ``expected_rt`` adds a residual of unsold day-ahead, because those hours
    are offered again in real time. ``offered`` aims at every host-hour.
    The residual is a scenario assumption used only to size demand.
    """
    n_da, n_rt = split_hosts(n_hosts, da_share)
    if basis == "offered":
        return float(n_hosts)
    if basis == "expected_rt":
        return float(n_rt) + float(unsold_residual) * float(n_da)
    return float(n_rt)


def _accept_at_reference(cfg: dict, site_type: str) -> float:
    """Fraction of elastic draws that can pay the unboosted reserve.

    Fixed mode does not screen on price, so the factor is 1. Quantities are
    grossed up by this factor so ``rt_target_load`` is the load that remains
    after the screen, at a price equal to the reference reserve.
    """
    renters_cfg = cfg["renters"]
    if str(renters_cfg.get("demand_mode", "fixed")) != "elastic":
        return 1.0
    params = curve_params(
        str(renters_cfg.get("elasticity_curve", "logistic")),
        str(renters_cfg.get("elasticity", "medium")),
        site_type,
    )
    return max(0.05, accept_probability(1.0, params))


def _calibrate_quantities(
    cfg: dict,
    renters: list[RenterAgent],
    pools: dict[str, PoolState],
    classes: dict[str, HardwareClass],
    da_share: float,
    p_base: float,
    rt_target: float,
    da_target: float,
) -> None:
    """Set slot quantities so expected load is near the configured target.

    Whales, the identical cohort, and anyone with an explicit quantity already
    set (whales, cohort) keep that quantity. Regular renters share the rest.
    Elastic mode grosses the target up by the share of draws that can pay the
    reference reserve, so the target is an effective load, not a latent one.
    """
    renters_cfg = cfg["renters"]
    basis = str(renters_cfg.get("load_basis", "rt_slice"))
    if "da_unsold_residual" in renters_cfg:
        residual = float(renters_cfg["da_unsold_residual"])
    else:
        residual = 0.15
    by_pool: dict[str, list[RenterAgent]] = {}
    for agent in renters:
        if not agent.rungs:
            continue
        by_pool.setdefault(agent.rungs[0].pool_id, []).append(agent)

    for pid, group in by_pool.items():
        pool = pools[pid]
        n_da, _n_rt = split_hosts(pool.n_hosts, da_share)
        expected_rt = _expected_rt_slots(
            pool.n_hosts, da_share, basis=basis, unsold_residual=residual
        )
        accept = _accept_at_reference(cfg, classes[pool.class_id].site_type)
        fixed = [a for a in group if a.whale or a.cohort == "identical"]
        regular_rt = [a for a in group if a.does_rt and a not in fixed]
        regular_da = [a for a in group if a.does_da and a not in fixed]
        rt_fixed = sum(a.rt_quantity * a.p_base for a in fixed if a.does_rt)
        da_fixed = sum(a.da_quantity * a.p_base for a in fixed if a.does_da)
        rt_qty = _share(rt_target * max(expected_rt, 0.0) / accept - rt_fixed, regular_rt, p_base)
        da_qty = _share(da_target * max(n_da, 0) / accept - da_fixed, regular_da, p_base)
        for agent in regular_rt:
            agent.rt_quantity = rt_qty
        for agent in regular_da:
            if agent not in regular_rt:
                agent.da_quantity = da_qty
            else:
                agent.da_quantity = da_qty if da_qty > 0 else agent.rt_quantity


def _share(target_slots: float, agents: list[RenterAgent], p_base: float) -> float:
    if not agents or p_base <= 0:
        return 0.25
    qty = float(target_slots) / (len(agents) * float(p_base))
    if qty <= 0:
        return 0.25
    return max(0.25, qty)
