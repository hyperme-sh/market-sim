"""Charts and a short markdown report.

Every artifact is labeled simulated. Throughput numbers that appear are the
scenario's input parameters, not measurements.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DISCLAIMER = (
    "SIMULATED. Synthetic inputs only. These figures are not measured "
    "Fyber Labs prices, utilization, host revenue, or throughput."
)


def write_run_outputs(result, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    result.rounds.to_csv(out_dir / "rounds.csv", index=False)
    result.day_ahead.to_csv(out_dir / "day_ahead.csv", index=False)
    result.reserves.to_csv(out_dir / "reserves.csv", index=False)
    pd.DataFrame([result.metrics]).to_csv(out_dir / "metrics.csv", index=False)
    _plot_run(result.rounds, float(result.metrics.get("target_util", 0.7)), out_dir)
    (out_dir / "report.md").write_text(render_run_report(result))


def render_run_report(result) -> str:
    m = result.metrics
    lines = [
        f"# {result.label} — simulated market report",
        "",
        f"> {DISCLAIMER}",
        "",
        "Token throughput in the scenario file is an input parameter used to",
        "back out a price. It is not a claim about any device.",
        "",
        "## Setup",
        "",
        f"- Seed `{m.get('seed')}`, horizon `{m.get('days')}` days, renters `{m.get('n_renters')}`.",
        f"- Day-ahead share `{m.get('day_ahead_share')}` (real-time share `{m.get('rt_share')}`).",
        f"- Controller target U* `{m.get('target_util')}`.",
        f"- Host entries `{m.get('entries')}`, exits `{m.get('exits')}`.",
        f"- Invariant violations recorded: `{m.get('violations')}`.",
        "",
        "## What the run did",
        "",
        _fmt("Steady-half std of log base returns (controller pools)", m.get("vol_steady_log_return")),
        _fmt("Full-sample std of log base returns", m.get("vol_all_log_return")),
        _fmt("Hourly std of log base returns", m.get("vol_hourly_log_return")),
        _fmt("Lag-1 autocorrelation of base (steady half)", m.get("base_autocorr_lag1")),
        _fmt("Mean utilization on controller pools", m.get("mean_utilization")),
        _fmt("Mean absolute gap vs U*", m.get("util_mae")),
        _fmt("Fraction of rounds within 0.10 of U*", m.get("frac_within_0.10_of_target")),
        _fmt("Fraction of rounds rationed (demand > supply)", m.get("frac_rationed")),
        _fmt("Mean base / reserve", m.get("mean_base_over_reserve")),
        _fmt("Fallback ladder steps per round", m.get("fallback_moves_per_round")),
        _fmt("Largest fallback cascade in one round (steps)", m.get("max_fallback_moves")),
        _fmt("Day-ahead price-taker rung-loss fraction, before the upgrade pass", m.get("da_rung_loss_frac")),
        _fmt("Day-ahead price-taker rung-loss fraction, after the upgrade pass", m.get("da_rung_loss_frac_after")),
        _fmt("Day-ahead downshift fraction before the upgrade pass", m.get("da_downshift_frac")),
        _fmt("Day-ahead downshift fraction after the upgrade pass", m.get("da_downshift_frac_after")),
        _fmt("Renters seated on a higher rung by the upgrade pass", m.get("da_upgrade_gains")),
        _fmt("Share of arrived real-time demand priced out of its preferred class", m.get("priced_out_share")),
        _fmt("Identical-order pay dispersion (std, $/box-hour)", m.get("identical_pay_dispersion")),
        _fmt("Mean max org share in rationed rounds", m.get("mean_max_org_share")),
        _fmt("Fraction of rationed rounds with an org above the share cap", m.get("frac_scarce_above_share_cap")),
        _fmt("Arrival-order mismatches / checks", f"{m.get('arrival_mismatches')} / {m.get('arrival_checks')}"),
        _fmt("Host net per offered box-hour / unboosted cost floor (break-even)", m.get("host_net_per_offered_vs_floor")),
        _fmt("Host net per sold box-hour / unboosted cost floor", m.get("host_net_per_sold_vs_floor")),
        _fmt("Renter surplus (willingness − pay), USD", m.get("renter_surplus")),
        _fmt("Mean applied floor boost on controller pools", m.get("mean_applied_boost")),
        _fmt("Peak-to-trough base swing outside the shock (worst pool, 8 rounds)", m.get("price_swing")),
        _fmt("Applied-boost range after the first day", m.get("boost_swing")),
        _fmt("Applied-boost direction reversals (steps larger than 0.01)", m.get("boost_reversals")),
        _fmt("Hours after trailing utilization crosses u_high until boost is near 1", m.get("boost_settle_hours")),
        _fmt("Shock peak multiple (peak / pre-shock mean)", m.get("shock_peak_multiple")),
        _fmt("Shock overshoot (peak/pre − 1) on the most moved pool", m.get("shock_overshoot")),
        _fmt("Hours after the shock until base stays within 5%", m.get("shock_settle_hours")),
        _fmt("Rounds after the shock until base stays within 5%", m.get("shock_settle_rounds")),
        _fmt("Minimum token-hour revenue minus host floor", m.get("min_token_revenue_minus_floor")),
        "",
        f"Shock pool used for overshoot: `{m.get('shock_pool') or 'n/a'}`.",
        "",
        "Thin pools (fewer than N hosts) are omitted from the volatility and",
        "utilization averages. Their base is pinned at reserve; "
        f"pinned={m.get('thin_base_pinned')}.",
        "",
    ]
    if m.get("rt_share_below_15pct"):
        lines.append(
            "This run's real-time share is below the memo's 15% floor. "
            "The simulator does not clamp the split; the sweep uses that to see the effect."
        )
        lines.append("")
    lines.extend(
        [
            "## How to read the rung-loss number",
            "",
            "Day-ahead first clears downward only. Rung-loss before the upgrade",
            "pass is the price-taker gap on that book: a higher rung whose final",
            "uniform price is inside the renter's willingness, while the renter",
            "holds a worse rung or nothing. When `day_ahead_upgrade` is on",
            "(the default), one re-clear then runs. Stayers bid the rung they",
            "hold; a renter who can afford a higher rung bids that rung instead.",
            "The committed prices, fills, and host revenue are that re-clear.",
            "Rung-loss after the pass is the same comparison on the committed book.",
            "The memo described the pass as optional; this simulator makes it",
            "the market rule unless the flag is off.",
            "",
            "Host net / floor uses the unboosted cost floor. The offered-hour",
            "ratio is the break-even metric under sparse utilization. A static",
            "`floor_boost` multiplies the floor before the take gross-up.",
            "Because depreciation dominates, boost b is roughly the same as",
            "depreciating at utilization u/b. Energy does not scale that way.",
            "",
            "## Files",
            "",
            "- `rounds.csv` — one row per pool per real-time round",
            "- `day_ahead.csv` — one row per pool per hour",
            "- `reserves.csv` — class floor and reserve used in the run",
            "- `metrics.csv` — the summary numbers above",
            "- `base_and_utilization.png`, `host_revenue.png`",
            "",
        ]
    )
    return "\n".join(lines)


def write_sweep_outputs(
    table: pd.DataFrame,
    out_dir: Path,
    by_class: pd.DataFrame | None = None,
    kind: str = "sweep",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "sweep.csv", index=False)
    if by_class is not None and not by_class.empty:
        by_class.to_csv(out_dir / "sweep_by_class.csv", index=False)
    if kind == "conditional_boost":
        _plot_conditional(table, out_dir)
    else:
        _plot_sweep(table, out_dir)
    (out_dir / "report.md").write_text(render_sweep_report(table, by_class=by_class, kind=kind))


def render_sweep_report(
    table: pd.DataFrame,
    by_class: pd.DataFrame | None = None,
    kind: str = "sweep",
) -> str:
    if kind == "boost":
        return _render_boost_report(table, by_class)
    if kind == "conditional_boost":
        return _render_conditional_report(table, by_class)
    if kind == "shock":
        return _render_shock_report(table)
    lines = [
        "# Parameter sweep — simulated",
        "",
        f"> {DISCLAIMER}",
        "",
        "One-at-a-time changes around the baseline scenario. Each row is its own",
        "seeded run. Lower steady volatility with utilization still near the",
        "target is the memo's selection rule; this report does not pick a winner",
        "for production.",
        "",
        "## Runs",
        "",
    ]
    show = [
        col
        for col in (
            "name",
            "vol_steady_log_return",
            "mean_utilization",
            "util_mae",
            "frac_rationed",
            "fallback_moves_per_round",
            "da_rung_loss_frac",
            "da_rung_loss_frac_after",
            "shock_overshoot",
            "identical_pay_dispersion",
            "host_net_per_sold_vs_floor",
            "host_net_per_offered_vs_floor",
            "priced_out_share",
        )
        if col in table.columns
    ]
    lines.append(_markdown_table(table[show]))
    lines.append("")
    if "vol_steady_log_return" in table.columns and not table.empty:
        quiet = table.loc[table["vol_steady_log_return"].idxmin()]
        lines.append(
            f"Lowest steady volatility in this grid: `{quiet['name']}` "
            f"at {quiet['vol_steady_log_return']:.4f}."
        )
        lines.append("")
    lines.append("Charts: `sweep_volatility.png`, `sweep_utilization.png`.")
    lines.append("")
    return "\n".join(lines)


def _render_boost_report(table: pd.DataFrame, by_class: pd.DataFrame | None) -> str:
    lines = [
        "# Floor boost × elasticity — simulated",
        "",
        f"> {DISCLAIMER}",
        "",
        "Synthetic demand. `floor_boost` multiplies the cost floor before the",
        "take gross-up (`reserve = floor × boost / (1 − take)`). Host-net ratios",
        "divide by the unboosted cost floor. The offered-hour ratio is the",
        "break-even metric: revenue per hour the box was online, against that",
        "cost. With depreciation dominating, boost b is roughly depreciation",
        "utilization u/b.",
        "",
        "Elasticity levels low / medium / high scale a constant-elasticity",
        "willingness tail (the baseline curve). A logistic curve is the other",
        "option (`elasticity_curve`). Datacenter classes are steeper than home",
        "and workstation classes at the same level. Willingness is anchored to",
        "the unboosted reserve, so a higher boost prices renters out instead of",
        "scaling their max prices up with it.",
        "",
        "## Pools that run the controller",
        "",
    ]
    show = [
        col
        for col in (
            "name",
            "floor_boost",
            "elasticity",
            "mean_utilization",
            "host_net_per_sold_vs_floor",
            "host_net_per_offered_vs_floor",
            "renter_surplus",
            "priced_out_share",
            "da_rung_loss_frac",
            "da_rung_loss_frac_after",
        )
        if col in table.columns
    ]
    lines.append(_markdown_table(table[show]))
    lines.append("")
    lines.append("## Per hardware class")
    lines.append("")
    lines.append(
        "Utilization is the mean on controller pools of that class. "
        "Priced-out share is arrived real-time quantity whose preferred-class "
        "max sits below the posted base, divided by arrived quantity."
    )
    lines.append("")
    if by_class is not None and not by_class.empty:
        lines.append(_markdown_table(by_class))
        lines.append("")
    lines.append("Charts: `sweep_volatility.png`, `sweep_utilization.png`.")
    lines.append("")
    return "\n".join(lines)


def _render_conditional_report(table: pd.DataFrame, by_class: pd.DataFrame | None) -> str:
    lines = [
        "# Conditional floor boost — simulated",
        "",
        f"> {DISCLAIMER}",
        "",
        "The boost follows trailing real-time utilization: the mean of the",
        "last `boost_window_hours` of clears (default 24 hours). A short",
        "window followed the diurnal dip and reversed the boost. This is",
        "not the base-price EMA. The window is",
        "read before the round and updated after it, and a cold start fills",
        "it with zeros so the boost opens at `b_max`. It stays at `b_max`",
        "while trailing utilization is at or below `u_low`, falls in a",
        "straight line to 1.0 at `u_high`, and is 1.0 above that. A pool",
        "with fewer than N hosts stays at `b_max` (`boost_on_thin_supply`).",
        "Hysteresis shifts both thresholds by `boost_hysteresis` in the",
        "direction trailing utilization has been moving. `boost_smooth`",
        "(0.25 in this grid) walks the applied boost part of the way to",
        "the schedule each real-time round, so a boundary crossing does",
        "not jump the reserve. Day-ahead uses that reserve once per day.",
        "Static mode, and a",
        "conditional band with both thresholds infinite, keep `b_max` on",
        "every round.",
        "",
        "Both books use δ = 0.025, κ = 3, λ = 1.5, day-ahead upgrade on,",
        "and constant-elasticity demand. The thin book is the original",
        "launch population with that willingness curve. The thick book is",
        "the recalibrated baseline population. Host-net ratios divide by",
        "the unboosted cost floor. Offered-hour coverage is the break-even",
        "metric. Price swing is the worst controller pool's largest",
        "8-round peak/trough of the base, outside the shock window, minus 1.",
        "Boost reversals count sign changes in the applied boost.",
        "",
        "## Book totals",
        "",
    ]
    show = [
        col
        for col in (
            "name",
            "book",
            "floor_boost_mode",
            "floor_boost",
            "boost_u_low",
            "boost_u_high",
            "elasticity",
            "mean_utilization",
            "mean_applied_boost",
            "host_net_per_offered_vs_floor",
            "priced_out_share",
            "da_rung_loss_frac",
            "da_rung_loss_frac_after",
            "price_swing",
            "boost_swing",
            "boost_reversals",
            "boost_settle_hours",
        )
        if col in table.columns
    ]
    lines.append(_markdown_table(table[show]))
    lines.append("")
    lines.append("## H100 and Jetson")
    lines.append("")
    lines.append(
        "Utilization is the mean on controller pools of that class. "
        "Offered-hour coverage includes every host of the class, including "
        "a thin pool. Priced-out share counts arrived real-time quantity "
        "on every pool of the class."
    )
    lines.append("")
    if by_class is not None and not by_class.empty:
        focus = by_class[by_class["class_id"].isin(["h100_80gb", "jetson_agx_orin_64"])]
        focus_cols = [
            col
            for col in (
                "name",
                "book",
                "class_id",
                "floor_boost",
                "floor_boost_mode",
                "elasticity",
                "mean_utilization",
                "mean_applied_boost",
                "host_net_per_offered_vs_floor",
                "priced_out_share",
            )
            if col in focus.columns
        ]
        lines.append(_markdown_table(focus[focus_cols]))
        lines.append("")
    lines.append("Chart: `boost_coverage.png`.")
    lines.append("")
    return "\n".join(lines)


def _render_shock_report(table: pd.DataFrame) -> str:
    lines = [
        "# H100 us-east shock, tighter corridor — simulated",
        "",
        f"> {DISCLAIMER}",
        "",
        "Same synthetic H100 us-east demand shock as the baseline. Figures are",
        "for that pool, not for whichever other pool moved most. Step size",
        "δ is 0.025 or 0.05. The corridor cap is tighter than the memo's",
        "starting κ=4, λ=2: κ is 2 or 3 and λ is 1.5. Peak multiple is the",
        "highest base in the shock window divided by the mean base over the",
        "four hours before the shock. Settle time is how long after the shock",
        "ends until four consecutive samples sit within 5% of the later-path",
        "median. A blank settle means the base did not meet that test inside",
        "the horizon.",
        "",
    ]
    show = [
        col
        for col in (
            "name",
            "delta",
            "kappa",
            "lambda_cap",
            "shock_pool",
            "shock_peak_multiple",
            "shock_overshoot",
            "shock_settle_rounds",
            "shock_settle_hours",
            "mean_utilization",
            "frac_rationed",
        )
        if col in table.columns
    ]
    lines.append(_markdown_table(table[show]))
    lines.append("")
    return "\n".join(lines)


def _plot_run(rounds: pd.DataFrame, target: float, out_dir: Path) -> None:
    if rounds.empty:
        return
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for pool, group in rounds.groupby("pool"):
        ordered = group.sort_values("round")
        axes[0].plot(ordered["round"], ordered["base"], label=pool, linewidth=1)
        axes[1].plot(ordered["round"], ordered["utilization"], label=pool, linewidth=1)
    axes[1].axhline(target, color="black", linestyle="--", linewidth=1, label=f"U*={target:.2f}")
    axes[0].set_ylabel("Base ($/box-hour)")
    axes[1].set_ylabel("Utilization")
    axes[1].set_xlabel("Real-time round")
    axes[0].set_title("Simulated base price (synthetic inputs)")
    axes[1].set_title("Simulated utilization (synthetic demand)")
    axes[0].legend(fontsize=7, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "base_and_utilization.png", dpi=120)
    plt.close(fig)

    if "applied_boost" in rounds.columns:
        fig, ax = plt.subplots(figsize=(11, 4))
        for pool, group in rounds.groupby("pool"):
            ordered = group.sort_values("round")
            ax.plot(ordered["round"], ordered["applied_boost"], label=pool, linewidth=1)
        ax.set_ylabel("Applied floor boost")
        ax.set_xlabel("Real-time round")
        ax.set_title("Simulated conditional boost (synthetic utilization)")
        ax.legend(fontsize=7, ncol=2, loc="upper right")
        fig.tight_layout()
        fig.savefig(out_dir / "applied_boost.png", dpi=120)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    for pool, group in rounds.groupby("pool"):
        hourly = group.groupby("hour").agg(net=("host_net", "sum"), offered=("offered_box_hours", "sum"), floor=("floor", "first"))
        hourly = hourly[hourly["offered"] > 0]
        if hourly.empty:
            continue
        ratio = hourly["net"] / (hourly["offered"] * hourly["floor"])
        ax.plot(ratio.index, ratio.values, label=pool, linewidth=1)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Hour")
    ax.set_ylabel("Real-time net / (offered box-hours × floor)")
    ax.set_title("Simulated real-time host net vs floor (excludes day-ahead)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "host_revenue.png", dpi=120)
    plt.close(fig)


def _plot_sweep(table: pd.DataFrame, out_dir: Path) -> None:
    if table.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(table["name"], table["vol_steady_log_return"])
    ax.set_xlabel("Std of log base returns, steady half")
    ax.set_title("Simulated sweep: base-price volatility")
    fig.tight_layout()
    fig.savefig(out_dir / "sweep_volatility.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(table["name"], table["mean_utilization"])
    if "target_util" in table.columns:
        for _idx, row in table.iterrows():
            pass
        ax.axvline(float(table["target_util"].iloc[0]), color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Mean utilization")
    ax.set_title("Simulated sweep: utilization")
    fig.tight_layout()
    fig.savefig(out_dir / "sweep_utilization.png", dpi=120)
    plt.close(fig)


def _plot_conditional(table: pd.DataFrame, out_dir: Path) -> None:
    """Utilization against offered-hour coverage. Lines mark 1.0× and 1.2×."""
    if table.empty or "host_net_per_offered_vs_floor" not in table.columns:
        return
    fig, ax = plt.subplots(figsize=(9, 6))
    books = list(table["book"].dropna().unique()) if "book" in table.columns else [""]
    colors = {"thick": "#1f4e79", "thin": "#c45911", "": "#555555"}
    markers = {1.0: "o", 1.3: "s", 1.5: "D"}
    for book in books:
        part = table[table["book"] == book] if "book" in table.columns else table
        if "floor_boost_mode" in part.columns:
            groups = part.groupby(["floor_boost_mode", "floor_boost"], dropna=False)
        else:
            groups = part.groupby("floor_boost")
        for key, group in groups:
            if isinstance(key, tuple):
                mode, boost = key
            else:
                mode, boost = "conditional", key
            marker = "X" if mode == "static" else markers.get(float(boost), "o")
            label = f"{book} b={boost}" + (" static" if mode == "static" else "")
            ax.scatter(
                group["mean_utilization"],
                group["host_net_per_offered_vs_floor"],
                label=label,
                c=colors.get(str(book), "#555555"),
                marker=marker,
                s=46,
                alpha=0.9,
            )
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, label="1.0× floor")
    ax.axhline(1.2, color="gray", linestyle=":", linewidth=1, label="1.2× floor")
    ax.set_xlabel("Mean utilization (controller pools)")
    ax.set_ylabel("Offered-hour host net / unboosted cost floor")
    ax.set_title("Simulated conditional boost: utilization vs offered-hour coverage")
    ax.legend(fontsize=7, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "boost_coverage.png", dpi=120)
    plt.close(fig)


def _fmt(label: str, value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        rendered = "n/a"
    elif isinstance(value, float):
        rendered = f"{value:.4f}"
    else:
        rendered = str(value)
    return f"- {label}: {rendered}"


def _markdown_table(frame: pd.DataFrame) -> str:
    headers = list(frame.columns)
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for _, row in frame.iterrows():
        cells = []
        for column in headers:
            value = row[column]
            if isinstance(value, float):
                cells.append("n/a" if math.isnan(value) else f"{value:.4f}")
            else:
                cells.append(str(value))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)
