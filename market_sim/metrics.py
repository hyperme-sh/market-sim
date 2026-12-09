"""Metrics for the open questions in the bid-process memo §7.

All figures are computed from a synthetic run. Names describe the calculation;
they are not measured Fyber market statistics.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from market_sim.clearing import ClearResult, PoolView, clear_day_ahead
from market_sim.orders import Order


def price_taker_rung_loss(orders: list[Order], result: ClearResult) -> dict[str, int]:
    """Compare the rung won with the best rung affordable at final prices.

    This is the day-ahead downward-only gap in the price-taker sense: a higher
    rung counts as affordable when its final uniform price is within the
    renter's willingness. It does not re-clear. A full pool can still show a
    gap, because the final price fell after the renter left.
    """
    comparable = 0
    gaps = 0
    downshifts = 0
    for order in orders:
        won = result.rung_won.get(order.order_id)
        best: int | None = None
        for index, rung in enumerate(order.rungs):
            price = result.final_price.get(rung.pool_id)
            if price is None:
                continue
            if rung.willingness + 1e-9 >= price:
                best = index
                break
        if best is None:
            continue
        comparable += 1
        if won is None or best < won:
            gaps += 1
            if won is not None and best < won:
                downshifts += 1
    return {"comparable": comparable, "gaps": gaps, "downshifts": downshifts}


def upgrade_pass_gains(
    orders: list[Order],
    result: ClearResult,
    pools: dict[str, PoolView],
    share_cap: float | None,
) -> int:
    """How many renters win a higher rung on one upgrade re-clear.

    Stayers bid the rung they already hold. A renter who can afford a higher
    rung at the final prices bids that rung instead. The count is renters who
    are then seated there. ``commit_upgrade_pass`` uses the same re-clear as
    the market outcome when the scenario turns the pass on.
    """
    _result, gains = commit_upgrade_pass(orders, result, pools, share_cap)
    return gains


def commit_upgrade_pass(
    orders: list[Order],
    result: ClearResult,
    pools: dict[str, PoolView],
    share_cap: float | None,
) -> tuple[ClearResult, int]:
    """One re-clear. Returns that result and how many renters moved up.

    Rung indexes on the returned fills are indexes into the original ladder.
    An empty book returns the downward-only result unchanged.
    """
    rebids: list[Order] = []
    chosen_index: dict[str, int] = {}
    attempting: set[str] = set()
    for order in orders:
        won = result.rung_won.get(order.order_id)
        current = won if won is not None else len(order.rungs)
        best: int | None = None
        for index, rung in enumerate(order.rungs):
            if index >= current:
                break
            price = result.final_price.get(rung.pool_id)
            if price is not None and rung.willingness + 1e-9 >= price:
                best = index
                break
        if best is not None:
            chosen = best
            attempting.add(order.order_id)
        elif won is not None:
            chosen = won
        else:
            continue
        chosen_index[order.order_id] = chosen
        rebids.append(
            Order(
                order_id=order.order_id,
                org_id=order.org_id,
                rungs=(order.rungs[chosen],),
                quantity=order.quantity,
                tip=0.0,
                tier_rank=order.tier_rank,
                lottery=order.lottery,
                kind="day_ahead",
                cohort=order.cohort,
            )
        )
    if not rebids or not attempting:
        return result, 0
    diagnostic = clear_day_ahead(rebids, pools, share_cap=share_cap, max_passes=1)
    gains = 0
    remapped: dict[str, int | None] = {order.order_id: None for order in orders}
    for order_id, won in diagnostic.rung_won.items():
        if won is None or order_id not in chosen_index:
            remapped[order_id] = None
            continue
        remapped[order_id] = chosen_index[order_id]
        if order_id in attempting:
            gains += 1
    for fill in diagnostic.fills:
        if fill.order_id in chosen_index:
            fill.rung_index = chosen_index[fill.order_id]
    diagnostic.rung_won = remapped
    return diagnostic, gains


def _std(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0
    return float(np.std(values, ddof=1))


def _autocorr(values: np.ndarray, lag: int = 1) -> float:
    if values.size <= lag + 1:
        return 0.0
    centered = values - values.mean()
    if float(np.dot(centered, centered)) <= 1e-18:
        return 0.0
    corr = np.corrcoef(centered[:-lag], centered[lag:])[0, 1]
    if math.isnan(float(corr)):
        return 0.0
    return float(corr)


def _log_returns(bases: np.ndarray) -> np.ndarray:
    bases = bases[bases > 0]
    if bases.size < 2:
        return np.array([], dtype=float)
    return np.diff(np.log(bases))


def summarize_run(
    rounds: pd.DataFrame,
    day_ahead: pd.DataFrame,
    *,
    target_util: float,
    share_cap: float | None,
    thin_pool_hosts: int,
    round_minutes: int,
    shock_start_hour: int,
    shock_end_hour: int,
    arrival_checks: int,
    arrival_mismatches: int,
    violations: list[str],
    pool_floors: dict[str, float],
    shock_pool_id: str = "",
) -> dict:
    """Reduce round and day-ahead tables to the memo's metric list."""
    metrics: dict = {
        "arrival_checks": arrival_checks,
        "arrival_mismatches": arrival_mismatches,
        "violations": len(violations),
        "target_util": target_util,
    }
    if rounds.empty:
        metrics["empty"] = True
        return metrics

    rounds_per_hour = max(1, 60 // int(round_minutes))
    controller = rounds[rounds["n_hosts"] >= thin_pool_hosts]
    thin = rounds[rounds["n_hosts"] < thin_pool_hosts]

    def _vol(frame: pd.DataFrame) -> float:
        vols = []
        for _pool, group in frame.groupby("pool"):
            ordered = group.sort_values("round")
            half = ordered.iloc[len(ordered) // 2 :]
            vols.append(_std(_log_returns(half["base"].to_numpy(dtype=float))))
        return float(np.mean(vols)) if vols else 0.0

    def _vol_all(frame: pd.DataFrame) -> float:
        vols = []
        for _pool, group in frame.groupby("pool"):
            ordered = group.sort_values("round")
            vols.append(_std(_log_returns(ordered["base"].to_numpy(dtype=float))))
        return float(np.mean(vols)) if vols else 0.0

    def _hourly_vol(frame: pd.DataFrame) -> float:
        vols = []
        for _pool, group in frame.groupby("pool"):
            hourly = group.groupby("hour")["base"].mean().to_numpy(dtype=float)
            vols.append(_std(_log_returns(hourly)))
        return float(np.mean(vols)) if vols else 0.0

    def _ac(frame: pd.DataFrame) -> float:
        cors = []
        for _pool, group in frame.groupby("pool"):
            ordered = group.sort_values("round")
            half = ordered.iloc[len(ordered) // 2 :]["base"].to_numpy(dtype=float)
            cors.append(_autocorr(half))
        return float(np.mean(cors)) if cors else 0.0

    metrics["vol_steady_log_return"] = _vol(controller) if not controller.empty else 0.0
    metrics["vol_all_log_return"] = _vol_all(controller) if not controller.empty else 0.0
    metrics["vol_hourly_log_return"] = _hourly_vol(controller) if not controller.empty else 0.0
    metrics["base_autocorr_lag1"] = _ac(controller) if not controller.empty else 0.0
    metrics["mean_utilization"] = float(controller["utilization"].mean()) if not controller.empty else float("nan")
    metrics["util_mae"] = (
        float((controller["utilization"] - target_util).abs().mean()) if not controller.empty else float("nan")
    )
    band = 0.10
    if not controller.empty:
        metrics["frac_within_0.10_of_target"] = float(
            ((controller["utilization"] - target_util).abs() <= band).mean()
        )
        metrics["frac_rationed"] = float(controller["scarce"].mean())
        metrics["mean_base_over_reserve"] = float((controller["base"] / controller["reserve"]).mean())
    else:
        metrics["frac_within_0.10_of_target"] = float("nan")
        metrics["frac_rationed"] = float("nan")
        metrics["mean_base_over_reserve"] = float("nan")
    metrics["thin_pool_rounds"] = int(len(thin))
    metrics["thin_base_pinned"] = (
        bool(np.allclose(thin["base"], thin["reserve"])) if not thin.empty else True
    )

    # Fallback moves are repeated on every pool row of a round; take one.
    per_round = rounds.groupby("round", as_index=False).first()
    metrics["fallback_moves_per_round"] = float(per_round["fallback_moves"].mean())
    metrics["max_fallback_moves"] = int(per_round["fallback_moves"].max())
    hit_by_round = rounds.groupby("round")["hit_cap"].max()
    metrics["clearing_cap_hits"] = int(hit_by_round.sum())

    cohort = rounds["cohort_pay_std"].dropna()
    metrics["identical_pay_dispersion"] = float(cohort.mean()) if not cohort.empty else 0.0

    scarce = rounds[rounds["scarce"]]
    if not scarce.empty and scarce["max_org_share"].notna().any():
        shares = scarce["max_org_share"].dropna()
        metrics["mean_max_org_share"] = float(shares.mean())
        metrics["mean_hhi"] = float(scarce["hhi"].dropna().mean()) if "hhi" in scarce else float("nan")
        if share_cap is not None:
            metrics["frac_scarce_above_share_cap"] = float((shares > float(share_cap) + 1e-6).mean())
        else:
            metrics["frac_scarce_above_share_cap"] = float("nan")
    else:
        metrics["mean_max_org_share"] = float("nan")
        metrics["mean_hhi"] = float("nan")
        metrics["frac_scarce_above_share_cap"] = float("nan")

    offered = float(rounds["offered_box_hours"].sum()) if "offered_box_hours" in rounds else 0.0
    # Offered is stored once per pool-hour on the first sub-round only.
    net = float(rounds["host_net"].sum())
    sold = float(rounds["sold_box_hours"].sum())
    metrics["host_net"] = net
    metrics["offered_box_hours"] = offered
    metrics["sold_box_hours"] = sold
    metrics["host_net_per_offered_vs_floor"] = _revenue_ratio(rounds, pool_floors, per="offered")
    metrics["host_net_per_sold_vs_floor"] = _revenue_ratio(rounds, pool_floors, per="sold")
    metrics["renter_surplus"] = float(rounds["renter_surplus"].sum())
    if not day_ahead.empty and "surplus" in day_ahead.columns:
        metrics["renter_surplus"] += float(day_ahead["surplus"].sum())

    if not day_ahead.empty:
        comp = int(day_ahead["rung_comparable"].sum())
        gaps = int(day_ahead["rung_gaps"].sum())
        down = int(day_ahead["downshifts"].sum())
        gains = int(day_ahead["upgrade_gains"].sum())
        metrics["da_rung_comparable"] = comp
        metrics["da_rung_loss_frac"] = (gaps / comp) if comp else 0.0
        metrics["da_downshift_frac"] = (down / comp) if comp else 0.0
        metrics["da_upgrade_gains"] = gains
        if "rung_gaps_after" in day_ahead.columns:
            comp_after = int(day_ahead["rung_comparable_after"].sum())
            gaps_after = int(day_ahead["rung_gaps_after"].sum())
            down_after = int(day_ahead["downshifts_after"].sum())
        else:
            comp_after, gaps_after, down_after = comp, gaps, down
        metrics["da_rung_comparable_after"] = comp_after
        metrics["da_rung_loss_frac_after"] = (gaps_after / comp_after) if comp_after else 0.0
        metrics["da_downshift_frac_after"] = (down_after / comp_after) if comp_after else 0.0
        metrics["da_upgrade_applied"] = (
            float(day_ahead["upgrade_applied"].max()) if "upgrade_applied" in day_ahead.columns else 0.0
        )
        metrics["da_mean_price_over_reserve"] = float(
            (day_ahead.loc[day_ahead["demand"] > 0, "price"] / day_ahead.loc[day_ahead["demand"] > 0, "reserve"]).mean()
        ) if (day_ahead["demand"] > 0).any() else float("nan")
    else:
        metrics["da_rung_comparable"] = 0
        metrics["da_rung_loss_frac"] = 0.0
        metrics["da_downshift_frac"] = 0.0
        metrics["da_upgrade_gains"] = 0
        metrics["da_rung_comparable_after"] = 0
        metrics["da_rung_loss_frac_after"] = 0.0
        metrics["da_downshift_frac_after"] = 0.0
        metrics["da_upgrade_applied"] = 0.0
        metrics["da_mean_price_over_reserve"] = float("nan")

    metrics.update(
        _shock_metrics(
            controller if not controller.empty else rounds,
            shock_start_hour,
            shock_end_hour,
            rounds_per_hour,
            round_minutes,
            shock_pool_id,
        )
    )
    token_gap = rounds["token_hourly_revenue"] - rounds["floor"]
    metrics["min_token_revenue_minus_floor"] = float(token_gap.min())
    if "potential_demand" in rounds.columns:
        potential = float(rounds["potential_demand"].sum())
        priced = float(rounds["priced_out_demand"].sum())
        metrics["priced_out_share"] = (priced / potential) if potential > 0 else float("nan")
    else:
        metrics["priced_out_share"] = float("nan")
    metrics.update(
        _boost_stability(
            controller if not controller.empty else rounds,
            round_minutes,
            shock_start_hour,
            shock_end_hour,
        )
    )
    return metrics


def _boost_stability(
    frame: pd.DataFrame,
    round_minutes: int,
    shock_start_hour: int,
    shock_end_hour: int,
    window: int = 8,
) -> dict:
    """Peak-to-trough base swings and whether the conditional boost flaps.

    ``price_swing`` is the worst controller pool's largest 8-round
    peak/trough of the base, minus 1, outside the shock window.
    ``boost_reversals`` counts sign changes in the applied boost when
    the step is larger than 0.01. ``boost_swing`` is the widest
    peak-to-trough of the applied boost after the trailing window has
    filled.
    ``boost_settle_hours`` is how long after trailing utilization first
    reaches ``u_high`` until the applied boost stays within 2% of 1.0 for
    four rounds. A static boost has no reversals and no settle time.
    """
    empty = {
        "price_swing": float("nan"),
        "boost_reversals": 0,
        "boost_swing": float("nan"),
        "boost_settle_hours": float("nan"),
        "mean_applied_boost": float("nan"),
    }
    if frame.empty or "base" not in frame.columns:
        return empty
    rounds_per_hour = max(1, 60 // int(round_minutes))
    start = shock_start_hour * rounds_per_hour
    end = shock_end_hour * rounds_per_hour
    swings: list[float] = []
    reversals = 0
    boost_spans: list[float] = []
    settles: list[float] = []
    boosts: list[float] = []
    has_boost = "applied_boost" in frame.columns
    for _pool, group in frame.groupby("pool"):
        ordered = group.sort_values("round")
        base = ordered["base"].to_numpy(dtype=float)
        rnd = ordered["round"].to_numpy()
        peak_ratio = 1.0
        span = min(window, len(base))
        for index in range(0, len(base) - span + 1):
            sl = slice(index, index + span)
            if np.any((rnd[sl] >= start) & (rnd[sl] < end)):
                continue
            lo = float(base[sl].min())
            hi = float(base[sl].max())
            if lo > 0:
                peak_ratio = max(peak_ratio, hi / lo)
        swings.append(peak_ratio - 1.0)
        if not has_boost:
            continue
        boost = ordered["applied_boost"].to_numpy(dtype=float)
        boosts.append(float(np.mean(boost)))
        warmup = min(boost.size // 2, rounds_per_hour * 24)
        filled = boost[warmup:] if warmup else boost
        if filled.size:
            boost_spans.append(float(filled.max() - filled.min()))
        signs: list[int] = []
        for delta in np.diff(boost):
            if abs(float(delta)) > 0.01:
                signs.append(1 if delta > 0 else -1)
        reversals += sum(1 for left, right in zip(signs, signs[1:]) if left != right)
        if "util_trail" not in ordered.columns or "boost_u_high" not in ordered.columns:
            continue
        u_high = float(ordered["boost_u_high"].iloc[0])
        if not np.isfinite(u_high):
            continue
        trail = ordered["util_trail"].to_numpy(dtype=float)
        crossed = np.flatnonzero(np.isfinite(trail) & (trail >= u_high))
        if crossed.size == 0:
            continue
        start_i = int(crossed[0])
        settle_i = None
        for index in range(start_i, len(boost) - 3):
            if np.all(np.abs(boost[index : index + 4] - 1.0) <= 0.02):
                settle_i = index - start_i
                break
        if settle_i is not None:
            settles.append(float(settle_i) * float(round_minutes) / 60.0)
    return {
        "price_swing": float(np.max(swings)) if swings else float("nan"),
        "boost_reversals": int(reversals),
        "boost_swing": float(np.max(boost_spans)) if boost_spans else float("nan"),
        "boost_settle_hours": float(np.mean(settles)) if settles else float("nan"),
        "mean_applied_boost": float(np.mean(boosts)) if boosts else float("nan"),
    }


def _revenue_ratio(rounds: pd.DataFrame, floors: dict[str, float], *, per: str) -> float:
    num = 0.0
    den = 0.0
    for pool, group in rounds.groupby("pool"):
        floor = floors.get(pool)
        if floor is None or floor <= 0:
            continue
        net = float(group["host_net"].sum())
        hours = float(group["sold_box_hours"].sum() if per == "sold" else group["offered_box_hours"].sum())
        if hours <= 0:
            continue
        num += net
        den += hours * floor
    if den <= 0:
        return float("nan")
    return num / den


def _shock_metrics(
    frame: pd.DataFrame,
    shock_start_hour: int,
    shock_end_hour: int,
    rounds_per_hour: int,
    round_minutes: int,
    focus_pool: str = "",
) -> dict:
    """Peak multiple and time-to-settle.

    When ``focus_pool`` is set, the figures are for that pool (the scenario's
    shocked class × region). Otherwise they use the pool with the largest
    peak rise. Peak multiple is peak base / pre-shock mean. Settle is the
    first post-shock index whose next four samples sit within 5% of the
    later-third median.
    """
    empty = {
        "shock_overshoot": float("nan"),
        "shock_peak_multiple": float("nan"),
        "shock_settle_rounds": float("nan"),
        "shock_settle_hours": float("nan"),
        "shock_pool": "",
    }
    if frame.empty:
        return empty
    start = shock_start_hour * rounds_per_hour
    end = shock_end_hour * rounds_per_hour
    groups = frame.groupby("pool")
    if focus_pool and focus_pool in groups.groups:
        pool_ids = [focus_pool]
    else:
        pool_ids = list(groups.groups)
    best = None
    for pool in pool_ids:
        group = groups.get_group(pool)
        ordered = group.sort_values("round")
        pre = ordered[(ordered["round"] >= start - 4 * rounds_per_hour) & (ordered["round"] < start)]
        window = ordered[(ordered["round"] >= start) & (ordered["round"] < end + 4 * rounds_per_hour)]
        if pre.empty or window.empty:
            continue
        pre_mean = float(pre["base"].mean())
        if pre_mean <= 0:
            continue
        peak = float(window["base"].max())
        overshoot = peak / pre_mean - 1.0
        post = ordered[ordered["round"] >= end]["base"].to_numpy(dtype=float)
        settle = _settle_rounds(post)
        if best is None or overshoot > best[0]:
            best = (overshoot, settle, pool, peak / pre_mean)
    if best is None:
        return empty
    settle_rounds = best[1] if best[1] is not None else float("nan")
    if best[1] is None:
        settle_hours = float("nan")
    else:
        settle_hours = float(best[1]) * float(round_minutes) / 60.0
    return {
        "shock_overshoot": best[0],
        "shock_peak_multiple": best[3],
        "shock_settle_rounds": settle_rounds,
        "shock_settle_hours": settle_hours,
        "shock_pool": best[2],
    }


def _settle_rounds(post: np.ndarray, hold: int = 4, tol: float = 0.05) -> int | None:
    if post.size < hold + 1:
        return None
    tail = post[max(0, post.size // 3) :]
    target = float(np.median(tail))
    if target <= 0:
        return None
    for index in range(0, post.size - hold + 1):
        window = post[index : index + hold]
        if np.all(np.abs(window / target - 1.0) <= tol):
            return int(index)
    return None


def org_shares(quantities_by_org: dict[str, float], supply: float) -> tuple[float, float]:
    """Return (max share, HHI) of accepted quantity."""
    if supply <= 0 or not quantities_by_org:
        return float("nan"), float("nan")
    shares = [qty / supply for qty in quantities_by_org.values() if qty > 0]
    if not shares:
        return 0.0, 0.0
    return max(shares), float(sum(share * share for share in shares))
