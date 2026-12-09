"""Run one seeded scenario.

Real-time rounds and day-ahead blocks call the clearing and controller
modules. Orders are prepaid: nothing is withdrawn after a round is built.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from market_sim.clearing import PoolView, allocation_key, clear_day_ahead, clear_realtime, org_quantity
from market_sim.controller import corridor_cap, update_base, update_ema
from market_sim.floor import TAKE_CERTIFIED_FULL_MODEL, conditional_floor_boost, reserve_per_hour
from market_sim.metrics import (
    commit_upgrade_pass,
    org_shares,
    price_taker_rung_loss,
    summarize_run,
)
from market_sim.orders import Order, apply_pain
from market_sim.scenario import PUBLIC_POOL, RenterAgent, World, build_world, diurnal_factor, split_hosts
from market_sim.token_pricing import quote_tokens


@dataclass
class SimResult:
    label: str
    rounds: pd.DataFrame
    day_ahead: pd.DataFrame
    metrics: dict
    reserves: pd.DataFrame
    class_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    violations: list[str] = field(default_factory=list)


def run_scenario(cfg: dict, *, rng: np.random.Generator | None = None) -> SimResult:
    world = build_world(cfg, rng)
    market = cfg["market"]
    controller = cfg["controller"]
    token_cfg = cfg.get("token", {})
    share_cap = _optional_float(market.get("share_cap"))
    tip_cap = _optional_float(market.get("tip_cap"))
    thin_n = int(market["thin_pool_hosts"])
    max_passes = int(market["max_passes"])
    alpha = float(market["smoothing_alpha"])
    hysteresis = float(market["hysteresis"])
    upgrade_on = bool(market.get("day_ahead_upgrade", True))
    delta = float(controller["delta"])
    target = float(controller["target_util"])
    kappa = float(controller["kappa"])
    lambda_cap = float(controller["lambda_cap"])
    shock = cfg["shock"]
    shock_start = int(float(shock["start_fraction"]) * world.hours_total)
    shock_end = min(world.hours_total, shock_start + int(shock["duration_hours"]))
    shock_class = str(shock["class_id"])
    shock_region = str(shock["region"])
    shock_mult = float(shock["multiplier"])

    prefill = float(token_cfg["synthetic_prefill_tokens_per_s"])
    decode = float(token_cfg["synthetic_decode_tokens_per_s"])
    u_batch = float(token_cfg["u_batch"])

    round_rows: list[dict] = []
    da_rows: list[dict] = []
    violations: list[str] = []
    arrival_checks = 0
    arrival_mismatches = 0
    unsold: dict[tuple[int, str], float] = {}
    global_round = 0

    for hour in range(world.hours_total):
        if hour % 24 == 0:
            _run_day_ahead(
                world,
                day=hour // 24,
                share_cap=share_cap,
                max_passes=max_passes,
                hysteresis=hysteresis,
                unsold=unsold,
                da_rows=da_rows,
                violations=violations,
                upgrade_on=upgrade_on,
            )
        hour_of_day = hour % 24
        factor = diurnal_factor(
            hour_of_day,
            float(cfg["renters"]["diurnal_peak_hour"]),
            float(cfg["renters"]["diurnal_amplitude"]),
        )
        for _sub in range(world.rounds_per_hour):
            _refresh_boost(world)
            views = _pool_views(world, hour, unsold)
            orders, priced = _sample_rt_orders(
                world,
                hour,
                factor,
                shock_start,
                shock_end,
                shock_class,
                shock_region,
                shock_mult,
                hysteresis,
            )
            if orders and global_round % 12 == 0:
                reversed_orders = list(reversed(orders))
                left = clear_realtime(
                    orders, views, share_cap=share_cap, tip_cap=tip_cap, max_passes=max_passes
                )
                right = clear_realtime(
                    reversed_orders, views, share_cap=share_cap, tip_cap=tip_cap, max_passes=max_passes
                )
                arrival_checks += 1
                if allocation_key(left) != allocation_key(right):
                    arrival_mismatches += 1
                result = left
            else:
                result = clear_realtime(
                    orders, views, share_cap=share_cap, tip_cap=tip_cap, max_passes=max_passes
                )
            _record_round(
                world,
                result,
                orders,
                hour,
                global_round,
                round_rows,
                violations,
                prefill,
                decode,
                u_batch,
                kappa,
                lambda_cap,
                delta,
                target,
                thin_n,
                alpha,
                priced,
            )
            global_round += 1
        if hour % 24 == 23:
            _host_entry_exit(world)

    rounds = pd.DataFrame(round_rows)
    day_ahead = pd.DataFrame(da_rows)
    floors = {pid: pool.floor for pid, pool in world.pools.items()}
    metrics = summarize_run(
        rounds,
        day_ahead,
        target_util=target,
        share_cap=share_cap,
        thin_pool_hosts=thin_n,
        round_minutes=int(market["round_minutes"]),
        shock_start_hour=shock_start,
        shock_end_hour=shock_end,
        arrival_checks=arrival_checks,
        arrival_mismatches=arrival_mismatches,
        violations=violations,
        pool_floors=floors,
        shock_pool_id=f"{shock_class}:{shock_region}",
    )
    metrics["host_net"] = float(sum(pool.net_revenue for pool in world.pools.values()))
    metrics["offered_box_hours"] = float(sum(pool.offered_box_hours for pool in world.pools.values()))
    metrics["sold_box_hours"] = float(sum(pool.sold_box_hours for pool in world.pools.values()))
    metrics["host_net_per_offered_vs_floor"] = _pool_ratio(world, per="offered")
    metrics["host_net_per_sold_vs_floor"] = _pool_ratio(world, per="sold")
    metrics["seed"] = int(cfg["seed"])
    metrics["days"] = int(cfg["days"])
    metrics["entries"] = int(sum(pool.entries for pool in world.pools.values()))
    metrics["exits"] = int(sum(pool.exits for pool in world.pools.values()))
    metrics["n_renters"] = len(world.renters)
    metrics["day_ahead_share"] = float(market["day_ahead_share"])
    metrics["rt_share"] = 1.0 - float(market["day_ahead_share"])
    metrics["rt_share_below_15pct"] = metrics["rt_share"] < 0.15 - 1e-12
    metrics["floor_boost"] = float(market.get("floor_boost", 1.0))
    metrics["demand_mode"] = str(cfg["renters"].get("demand_mode", "fixed"))
    metrics["elasticity"] = str(cfg["renters"].get("elasticity", ""))
    metrics["day_ahead_upgrade"] = upgrade_on
    class_metrics = _class_metrics(world, rounds, day_ahead, thin_n)
    reserve_rows = [
        {
            "pool": pool.pool_id,
            "class_id": pool.class_id,
            "region": pool.region,
            "floor": pool.floor,
            "floor_boost": pool.floor_boost,
            "boosted_floor": pool.boosted_floor,
            "reference_reserve": pool.reference_reserve,
            "reserve": pool.reserve,
            "full_model_reserve": pool.full_model_reserve,
            "final_hosts": pool.n_hosts,
            "entries": pool.entries,
            "exits": pool.exits,
            "host_net": pool.net_revenue,
            "offered_box_hours": pool.offered_box_hours,
            "sold_box_hours": pool.sold_box_hours,
        }
        for pool in world.pools.values()
    ]
    return SimResult(
        label=str(cfg.get("label", "scenario")),
        rounds=rounds,
        day_ahead=day_ahead,
        metrics=metrics,
        reserves=pd.DataFrame(reserve_rows),
        class_metrics=class_metrics,
        violations=violations,
    )


def _optional_float(value) -> float | None:
    if value is None:
        return None
    return float(value)


def _refresh_boost(world: World) -> None:
    """Set each conditional pool's reserve from its trailing utilization.

    The series is the mean of the last ``boost_window`` real-time
    utilizations, not the base-price EMA. The window is updated after the
    round, so the reserve lags the clear. Day-ahead hours reuse the last
    real-time reading. A cold start seeds the window with zeros, so the
    boost opens at ``b_max`` and fades only as busy rounds replace those
    zeros. Static pools are left at ``b_max``. A conditional pool with
    fewer than N hosts uses ``b_max`` when ``boost_on_thin_supply`` is on.
    """
    if not any(pool.boost_mode == "conditional" for pool in world.pools.values()):
        return
    market = world.cfg["market"]
    full_take = float(world.cfg.get("token", {}).get("take", TAKE_CERTIFIED_FULL_MODEL))
    thin_n = int(market["thin_pool_hosts"])
    hyst = float(market.get("boost_hysteresis", 0.03))
    thin_supply = bool(market.get("boost_on_thin_supply", True))
    smooth = float(market.get("boost_smooth", 1.0))
    if not 0 < smooth <= 1:
        raise ValueError("boost_smooth must be in (0, 1]")
    for pool in world.pools.values():
        if pool.boost_mode != "conditional":
            continue
        window = max(1, int(pool.boost_window))
        trail = _trailing_mean(pool.util_history, window)
        direction = pool.boost_direction
        if trail is None:
            boost = pool.floor_boost
            direction = 0
        else:
            if pool.util_trail is not None:
                if trail > pool.util_trail + hyst * 0.5:
                    direction = 1
                elif trail < pool.util_trail - hyst * 0.5:
                    direction = -1
            if thin_supply and pool.n_hosts < thin_n:
                boost = pool.floor_boost
            else:
                boost = conditional_floor_boost(
                    trail,
                    pool.floor_boost,
                    pool.boost_u_low,
                    pool.boost_u_high,
                    hysteresis=hyst,
                    direction=direction,
                )
            pool.util_trail = trail
        if smooth < 1.0:
            boost = pool.applied_boost + smooth * (boost - pool.applied_boost)
        pool.boost_direction = direction
        _install_boost(pool, boost, world.take, full_take)


def _trailing_mean(history: list[float], window: int) -> float | None:
    if not history:
        return None
    sample = history[-window:]
    return float(sum(sample) / len(sample))


def _install_boost(pool, boost: float, take: float, full_take: float) -> None:
    """Point the live reserve at ``boost`` without pulling the base down."""
    pool.applied_boost = float(boost)
    pool.boosted_floor = pool.floor * float(boost)
    pool.reserve = reserve_per_hour(pool.floor, take, boost)
    pool.full_model_reserve = reserve_per_hour(pool.floor, full_take, boost)
    if pool.base < pool.reserve:
        pool.base = pool.reserve
    if pool.ema < pool.reserve:
        pool.ema = pool.reserve


def _pool_views(world: World, hour: int, unsold: dict[tuple[int, str], float]) -> dict[str, PoolView]:
    da_share = float(world.cfg["market"]["day_ahead_share"])
    thin_n = int(world.cfg["market"]["thin_pool_hosts"])
    views: dict[str, PoolView] = {}
    for pool in world.pools.values():
        if pool.n_hosts < thin_n:
            pool.base = pool.reserve
        _n_da, n_rt = split_hosts(pool.n_hosts, da_share)
        extra = float(unsold.get((hour, pool.pool_id), 0.0))
        views[pool.pool_id] = PoolView(
            pool_id=pool.pool_id,
            supply=max(0.0, n_rt + extra),
            base=pool.base,
            reserve=pool.reserve,
            kind="hardware",
        )
    if world.public_price is not None:
        views[PUBLIC_POOL] = PoolView(
            pool_id=PUBLIC_POOL,
            supply=1.0e12,
            base=world.public_price,
            reserve=world.public_price,
            kind="public_fallback",
        )
    return views


def _sample_rt_orders(
    world: World,
    hour: int,
    factor: float,
    shock_start: int,
    shock_end: int,
    shock_class: str,
    shock_region: str,
    shock_mult: float,
    hysteresis: float,
) -> tuple[list[Order], dict[str, dict[str, float]]]:
    ema = {pool.pool_id: pool.ema for pool in world.pools.values()}
    if world.public_price is not None:
        ema[PUBLIC_POOL] = world.public_price
    herd_keys = sorted({(agent.region, agent.top_class) for agent in world.renters if agent.herd})
    herd_draws: dict[tuple[str, str], bool] = {}
    for region, class_id in herd_keys:
        p_base = _group_p(world, region, class_id)
        p = _participation(
            region, class_id, factor, hour, shock_start, shock_end, shock_class, shock_region, shock_mult, p_base
        )
        herd_draws[(region, class_id)] = bool(world.rng.random() < p)

    orders: list[Order] = []
    priced: dict[str, dict[str, float]] = {
        pool.pool_id: {"potential": 0.0, "priced_out": 0.0} for pool in world.pools.values()
    }
    for agent in world.renters:
        if not agent.does_rt or agent.rt_quantity <= 0:
            continue
        if agent.herd:
            active = herd_draws.get((agent.region, agent.top_class), False)
        else:
            p = _participation(
                agent.region,
                agent.top_class,
                factor,
                hour,
                shock_start,
                shock_end,
                shock_class,
                shock_region,
                shock_mult,
                agent.p_base,
            )
            active = bool(world.rng.random() < p)
        if not active:
            continue
        top = agent.rungs[0]
        screen = priced.get(top.pool_id)
        if screen is not None:
            screen["potential"] += agent.rt_quantity
            posted = world.pools[top.pool_id].base
            if top.max_price + 1e-9 < posted:
                screen["priced_out"] += agent.rt_quantity
        order = _order_from_agent(agent, quantity=agent.rt_quantity, kind="realtime", rng=world.rng)
        effective = apply_pain(order, ema, agent.pain, hysteresis=hysteresis)
        if effective is not None and effective.quantity > 0:
            orders.append(effective)
    return orders, priced


def _group_p(world: World, region: str, class_id: str) -> float:
    for agent in world.renters:
        if agent.herd and agent.region == region and agent.top_class == class_id:
            return agent.p_base
    return float(world.cfg["renters"]["p_base"])


def _participation(
    region: str,
    class_id: str,
    factor: float,
    hour: int,
    shock_start: int,
    shock_end: int,
    shock_class: str,
    shock_region: str,
    shock_mult: float,
    p_base: float,
) -> float:
    scale = factor
    if shock_start <= hour < shock_end and class_id == shock_class and region == shock_region:
        scale *= shock_mult
    return min(0.98, max(0.0, p_base * scale))


def _order_from_agent(agent: RenterAgent, *, quantity: float, kind: str, rng: np.random.Generator) -> Order:
    return Order(
        order_id=agent.agent_id,
        org_id=agent.org_id,
        rungs=agent.rungs,
        quantity=quantity,
        tip=agent.tip,
        tier_rank=agent.tier_rank,
        lottery=int(rng.integers(0, 2**31 - 1)),
        kind=kind,
        cohort=agent.cohort,
    )


def _run_day_ahead(
    world: World,
    *,
    day: int,
    share_cap: float | None,
    max_passes: int,
    hysteresis: float,
    unsold: dict[tuple[int, str], float],
    da_rows: list[dict],
    violations: list[str],
    upgrade_on: bool,
) -> None:
    da_share = float(world.cfg["market"]["day_ahead_share"])
    ema = {pool.pool_id: pool.ema for pool in world.pools.values()}
    if world.public_price is not None:
        ema[PUBLIC_POOL] = world.public_price
    peak = float(world.cfg["renters"]["diurnal_peak_hour"])
    amplitude = float(world.cfg["renters"]["diurnal_amplitude"])
    shock = world.cfg["shock"]
    shock_start = int(float(shock["start_fraction"]) * world.hours_total)
    shock_end = min(world.hours_total, shock_start + int(shock["duration_hours"]))

    # One reserve for the day. The trailing window does not move during
    # day-ahead, and smoothing must not take 24 steps before the next
    # real-time round.
    _refresh_boost(world)
    for hour_of_day in range(24):
        hour = day * 24 + hour_of_day
        if hour >= world.hours_total:
            break
        factor = diurnal_factor(hour_of_day, peak, amplitude)
        views = _da_views(world, da_share)
        orders = _sample_da_orders(
            world,
            hour,
            factor,
            shock_start,
            shock_end,
            str(shock["class_id"]),
            str(shock["region"]),
            float(shock["multiplier"]),
            ema,
            hysteresis,
        )
        downward = clear_day_ahead(orders, views, share_cap=share_cap, max_passes=max_passes)
        loss_before = price_taker_rung_loss(orders, downward)
        if upgrade_on and orders:
            result, gains = commit_upgrade_pass(orders, downward, views, share_cap)
            loss_after = price_taker_rung_loss(orders, result)
        else:
            result = downward
            gains = 0
            loss_after = loss_before
        marker = next(iter(world.pools))
        sold_by_pool: dict[str, float] = {}
        net_by_pool: dict[str, float] = {}
        surplus_by_pool: dict[str, float] = {}
        for fill in result.fills:
            surplus_by_pool[fill.pool_id] = surplus_by_pool.get(fill.pool_id, 0.0) + (
                (fill.willingness - fill.pay_per_hour) * fill.quantity
            )
            if fill.pool_id not in world.pools:
                continue
            sold_by_pool[fill.pool_id] = sold_by_pool.get(fill.pool_id, 0.0) + fill.quantity
            gross = fill.pay_per_hour * fill.quantity
            net_by_pool[fill.pool_id] = net_by_pool.get(fill.pool_id, 0.0) + gross * (1.0 - world.take)
            pool = world.pools[fill.pool_id]
            if fill.pay_per_hour + 1e-8 < pool.reserve:
                violations.append(
                    f"day-ahead hour {hour} {fill.pool_id} pay {fill.pay_per_hour:.6f} < reserve {pool.reserve:.6f}"
                )
        for pool in world.pools.values():
            stats = result.pools.get(pool.pool_id)
            supply = stats.supply if stats else 0.0
            sold = sold_by_pool.get(pool.pool_id, 0.0)
            unsold[(hour, pool.pool_id)] = max(0.0, supply - sold)
            price = result.final_price.get(pool.pool_id)
            demand = stats.demand if stats else 0.0
            if demand > 0 and price is not None:
                pool.da_prices.append(float(price))
                del pool.da_prices[:- 7 * 24]
            pool.day_net += net_by_pool.get(pool.pool_id, 0.0)
            pool.day_sold += sold
            public_surplus = surplus_by_pool.get(PUBLIC_POOL, 0.0)
            da_rows.append(
                {
                    "day": day,
                    "hour": hour,
                    "pool": pool.pool_id,
                    "supply": supply,
                    "demand": demand,
                    "sold": sold,
                    "price": price if price is not None else pool.reserve,
                    "reserve": pool.reserve,
                    "rung_comparable": loss_before["comparable"] if pool.pool_id == marker else 0,
                    "rung_gaps": loss_before["gaps"] if pool.pool_id == marker else 0,
                    "downshifts": loss_before["downshifts"] if pool.pool_id == marker else 0,
                    "rung_comparable_after": loss_after["comparable"] if pool.pool_id == marker else 0,
                    "rung_gaps_after": loss_after["gaps"] if pool.pool_id == marker else 0,
                    "downshifts_after": loss_after["downshifts"] if pool.pool_id == marker else 0,
                    "upgrade_gains": gains if pool.pool_id == marker else 0,
                    "upgrade_applied": 1 if upgrade_on and pool.pool_id == marker else 0,
                    "surplus": surplus_by_pool.get(pool.pool_id, 0.0)
                    + (public_surplus if pool.pool_id == marker else 0.0),
                }
            )


def _da_views(world: World, da_share: float) -> dict[str, PoolView]:
    views: dict[str, PoolView] = {}
    for pool in world.pools.values():
        n_da, _n_rt = split_hosts(pool.n_hosts, da_share)
        views[pool.pool_id] = PoolView(
            pool_id=pool.pool_id,
            supply=float(n_da),
            base=pool.base,
            reserve=pool.reserve,
            kind="hardware",
        )
    if world.public_price is not None:
        views[PUBLIC_POOL] = PoolView(
            pool_id=PUBLIC_POOL,
            supply=1.0e12,
            base=world.public_price,
            reserve=world.public_price,
            kind="public_fallback",
        )
    return views


def _sample_da_orders(
    world: World,
    hour: int,
    factor: float,
    shock_start: int,
    shock_end: int,
    shock_class: str,
    shock_region: str,
    shock_mult: float,
    ema: dict[str, float],
    hysteresis: float,
) -> list[Order]:
    """Day-ahead pain is applied per hour so hysteresis can move within the day.

    Notify counts will include these checks. Clearing itself only sees the
    effective ladder.
    """
    herd_keys = sorted({(agent.region, agent.top_class) for agent in world.renters if agent.herd and agent.does_da})
    herd_draws: dict[tuple[str, str], bool] = {}
    for region, class_id in herd_keys:
        p = _participation(
            region,
            class_id,
            factor,
            hour,
            shock_start,
            shock_end,
            shock_class,
            shock_region,
            shock_mult,
            _group_p(world, region, class_id),
        )
        herd_draws[(region, class_id)] = bool(world.rng.random() < p)
    orders: list[Order] = []
    for agent in world.renters:
        if not agent.does_da or agent.da_quantity <= 0:
            continue
        if agent.herd:
            active = herd_draws.get((agent.region, agent.top_class), False)
        else:
            p = _participation(
                agent.region,
                agent.top_class,
                factor,
                hour,
                shock_start,
                shock_end,
                shock_class,
                shock_region,
                shock_mult,
                agent.p_base,
            )
            active = bool(world.rng.random() < p)
        if not active:
            continue
        order = _order_from_agent(agent, quantity=agent.da_quantity, kind="day_ahead", rng=world.rng)
        effective = apply_pain(order, ema, agent.pain, hysteresis=hysteresis)
        if effective is not None:
            orders.append(effective)
    return orders


def _record_round(
    world: World,
    result,
    orders: list[Order],
    hour: int,
    global_round: int,
    rows: list[dict],
    violations: list[str],
    prefill: float,
    decode: float,
    u_batch: float,
    kappa: float,
    lambda_cap: float,
    delta: float,
    target: float,
    thin_n: int,
    alpha: float,
    priced: dict[str, dict[str, float]],
) -> None:
    cohort_pays: dict[str, list[float]] = {}
    surplus_by_pool: dict[str, float] = {}
    net_by_pool: dict[str, float] = {}
    sold_by_pool: dict[str, float] = {}
    pay_sum: dict[str, float] = {}
    pay_qty: dict[str, float] = {}
    public_surplus = 0.0
    for fill in result.fills:
        pool = world.pools.get(fill.pool_id)
        if pool is None:
            public_surplus += (fill.willingness - fill.pay_per_hour) * world.hours_per_round * fill.quantity
            continue
        if fill.pay_per_hour + 1e-8 < pool.reserve:
            violations.append(
                f"round {global_round} {fill.pool_id} pay {fill.pay_per_hour:.6f} < reserve {pool.reserve:.6f}"
            )
        gross = fill.pay_per_hour * world.hours_per_round * fill.quantity
        net_by_pool[fill.pool_id] = net_by_pool.get(fill.pool_id, 0.0) + gross * (1.0 - world.take)
        sold_by_pool[fill.pool_id] = sold_by_pool.get(fill.pool_id, 0.0) + world.hours_per_round * fill.quantity
        surplus_by_pool[fill.pool_id] = surplus_by_pool.get(fill.pool_id, 0.0) + (
            (fill.willingness - fill.pay_per_hour) * world.hours_per_round * fill.quantity
        )
        pay_sum[fill.pool_id] = pay_sum.get(fill.pool_id, 0.0) + fill.pay_per_hour * fill.quantity
        pay_qty[fill.pool_id] = pay_qty.get(fill.pool_id, 0.0) + fill.quantity
        if fill.pool_id not in cohort_pays:
            cohort_pays[fill.pool_id] = []
        order_cohort = _cohort_of(orders, fill.order_id)
        if order_cohort == "identical":
            cohort_pays[fill.pool_id].append(fill.pay_per_hour)

    first_pool = True
    for pool in world.pools.values():
        stats = result.pools.get(pool.pool_id)
        demand = stats.demand if stats else 0.0
        supply = stats.supply if stats else 0.0
        util = stats.utilization if stats else 0.0
        scarce = stats.scarce if stats else False
        posted = pool.base
        cap = corridor_cap(pool.reserve, pool.da_prices, kappa, lambda_cap)
        new_base, _util, _updated = update_base(
            posted,
            demand,
            supply,
            pool.n_hosts,
            target=target,
            delta=delta,
            reserve=pool.reserve,
            cap=cap,
            thin_pool_hosts=thin_n,
        )
        if new_base + 1e-8 < pool.reserve or new_base > cap + 1e-6:
            violations.append(
                f"round {global_round} {pool.pool_id} base {new_base:.6f} outside [{pool.reserve:.6f}, {cap:.6f}]"
            )
        quote = quote_tokens(pool.full_model_reserve, posted, prefill, decode, u_batch)
        if quote.prefill_hourly_revenue + 1e-8 < pool.floor:
            violations.append(
                f"round {global_round} {pool.pool_id} token revenue {quote.prefill_hourly_revenue:.6f} < floor {pool.floor:.6f}"
            )
        shares = org_quantity(result, pool.pool_id)
        max_share, hhi = org_shares(shares, supply)
        pays = cohort_pays.get(pool.pool_id, [])
        if len(pays) >= 2:
            cohort_std = float(np.std(np.array(pays, dtype=float), ddof=1))
        else:
            cohort_std = float("nan")
        # Host-hours are counted once per clock hour, on the first sub-round,
        # so real-time rounds do not multiply the day.
        offered = float(pool.n_hosts) if global_round % world.rounds_per_hour == 0 else 0.0
        if first_pool:
            # fallback_moves is a round-level count; keep it on every row but
            # metrics collapse with groupby.first.
            first_pool = False
        rows.append(
            {
                "round": global_round,
                "hour": hour,
                "pool": pool.pool_id,
                "class_id": pool.class_id,
                "region": pool.region,
                "base": posted,
                "reserve": pool.reserve,
                "floor": pool.floor,
                "cap": cap,
                "n_hosts": pool.n_hosts,
                "thin": pool.n_hosts < thin_n,
                "supply": supply,
                "demand": demand,
                "utilization": util,
                "scarce": scarce,
                "passes": result.passes,
                "hit_cap": result.hit_iteration_cap,
                "fallback_moves": result.fallback_moves,
                "mean_pay": (pay_sum.get(pool.pool_id, 0.0) / pay_qty[pool.pool_id]) if pay_qty.get(pool.pool_id, 0) else posted,
                "host_net": net_by_pool.get(pool.pool_id, 0.0),
                "offered_box_hours": offered,
                "sold_box_hours": sold_by_pool.get(pool.pool_id, 0.0),
                "renter_surplus": surplus_by_pool.get(pool.pool_id, 0.0) + (public_surplus if pool.pool_id == next(iter(world.pools)) else 0.0),
                "token_in_per_million": quote.price_in_per_million,
                "token_out_per_million": quote.price_out_per_million,
                "token_hourly_revenue": quote.prefill_hourly_revenue,
                "cohort_pay_std": cohort_std,
                "max_org_share": max_share,
                "hhi": hhi,
                "potential_demand": priced.get(pool.pool_id, {}).get("potential", 0.0),
                "priced_out_demand": priced.get(pool.pool_id, {}).get("priced_out", 0.0),
                "applied_boost": pool.applied_boost,
                "util_trail": pool.util_trail if pool.util_trail is not None else float("nan"),
                "boost_u_low": pool.boost_u_low,
                "boost_u_high": pool.boost_u_high,
            }
        )
        pool.day_net += net_by_pool.get(pool.pool_id, 0.0)
        pool.day_sold += sold_by_pool.get(pool.pool_id, 0.0)
        if offered:
            pool.day_offered += offered
        pool.ema = update_ema(pool.ema, posted, alpha)
        pool.base = new_base
        if pool.n_hosts < thin_n:
            pool.base = pool.reserve
        _push_utilization(pool, util)


def _push_utilization(pool, utilization: float) -> None:
    if pool.boost_mode != "conditional":
        return
    window = max(1, int(pool.boost_window))
    pool.util_history.append(float(utilization))
    if len(pool.util_history) > window:
        del pool.util_history[:-window]


def _cohort_of(orders: list[Order], order_id: str) -> str:
    for order in orders:
        if order.order_id == order_id:
            return order.cohort
    return ""


def _host_entry_exit(world: World) -> None:
    hosts_cfg = world.cfg["hosts"]
    margin = float(hosts_cfg.get("entry_margin", 0.15))
    exit_days = int(hosts_cfg.get("exit_below_floor_days", 2))
    p_entry = float(hosts_cfg.get("entry_probability", 0.0))
    p_exit = float(hosts_cfg.get("exit_probability", 0.0))
    max_n = int(hosts_cfg.get("max_per_pool", 10_000))
    min_n = int(hosts_cfg.get("min_per_pool", 1))
    for pool in world.pools.values():
        offered = pool.day_offered
        ratio = (pool.day_net / offered) if offered > 0 else 0.0
        if ratio > pool.floor * (1.0 + margin) and pool.n_hosts < max_n:
            if float(world.rng.random()) < p_entry:
                pool.n_hosts += 1
                pool.entries += 1
        if ratio < pool.floor:
            pool.below_floor_days += 1
        else:
            pool.below_floor_days = 0
        if pool.below_floor_days >= exit_days and pool.n_hosts > min_n:
            if float(world.rng.random()) < p_exit:
                pool.n_hosts -= 1
                pool.exits += 1
                pool.below_floor_days = 0
        pool.offered_box_hours += pool.day_offered
        pool.net_revenue += pool.day_net
        pool.sold_box_hours += pool.day_sold
        pool.day_offered = 0.0
        pool.day_net = 0.0
        pool.day_sold = 0.0


def _pool_ratio(world: World, *, per: str) -> float:
    numerator = 0.0
    denominator = 0.0
    for pool in world.pools.values():
        hours = pool.sold_box_hours if per == "sold" else pool.offered_box_hours
        if hours <= 0 or pool.floor <= 0:
            continue
        numerator += pool.net_revenue
        denominator += hours * pool.floor
    if denominator <= 0:
        return float("nan")
    return numerator / denominator


def _class_metrics(
    world: World,
    rounds: pd.DataFrame,
    day_ahead: pd.DataFrame,
    thin_n: int,
) -> pd.DataFrame:
    """Per-class utilization, break-even, surplus, and priced-out share.

    Revenue ratios divide host net by the unboosted cost floor. The offered-hour
    ratio is the break-even metric: revenue per hour the box was online, against
    the cost floor before ``floor_boost``.
    """
    rows = []
    class_ids = sorted({pool.class_id for pool in world.pools.values()})
    for class_id in class_ids:
        members = [pool for pool in world.pools.values() if pool.class_id == class_id]
        net = sum(pool.net_revenue for pool in members)
        offered = sum(pool.offered_box_hours for pool in members)
        sold = sum(pool.sold_box_hours for pool in members)
        floor = members[0].floor
        if rounds.empty:
            util = float("nan")
            potential = 0.0
            priced = 0.0
            rt_surplus = 0.0
        else:
            sub = rounds[(rounds["class_id"] == class_id) & (rounds["n_hosts"] >= thin_n)]
            all_rows = rounds[rounds["class_id"] == class_id]
            util = float(sub["utilization"].mean()) if not sub.empty else float("nan")
            # Priced-out counts every arrived order of the class, including
            # pools that are too thin to run the controller.
            potential = float(all_rows["potential_demand"].sum()) if not all_rows.empty else 0.0
            priced = float(all_rows["priced_out_demand"].sum()) if not all_rows.empty else 0.0
            rt_surplus = float(all_rows["renter_surplus"].sum()) if not all_rows.empty else 0.0
            if not all_rows.empty and "applied_boost" in all_rows.columns:
                applied = float(all_rows["applied_boost"].mean())
            else:
                applied = float(members[0].applied_boost)
        da_surplus = 0.0
        if not day_ahead.empty:
            mask = day_ahead["pool"].astype(str).str.startswith(class_id + ":")
            da_surplus = float(day_ahead.loc[mask, "surplus"].sum())
        rows.append(
            {
                "class_id": class_id,
                "mean_utilization": util,
                "host_net_per_sold_vs_floor": (net / (sold * floor)) if sold > 0 and floor > 0 else float("nan"),
                "host_net_per_offered_vs_floor": (net / (offered * floor)) if offered > 0 and floor > 0 else float("nan"),
                "renter_surplus": rt_surplus + da_surplus,
                "priced_out_share": (priced / potential) if potential > 0 else float("nan"),
                "floor": floor,
                "floor_boost": members[0].floor_boost,
                "mean_applied_boost": applied if not rounds.empty else float(members[0].applied_boost),
                "reserve": members[0].reserve,
            }
        )
    return pd.DataFrame(rows)
