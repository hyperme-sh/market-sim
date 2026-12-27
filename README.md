# market-sim

Synthetic market simulator for Hypermesh hardware-lease pricing research.

The model combines hardware cost floors, reserves, real-time price adjustments, renter fallback choices, and day-ahead clearing. The scenario files specify the take rates and hourly inputs.

**Every run is simulated from scenario parameters.** Outputs are not measured Fyber Labs prices, utilization, host revenue, or throughput. The token layer takes a throughput *input*; the package does not claim a tokens/s figure for any device.

See [model assumptions](docs/memo-mapping.md) for the clearing rules and their implementation.

## Setup

Python 3.11+. From the repo root:

```bash
python -m pip install -c requirements.txt -e ".[dev]"
```

`uv` works the same way if you have it: `uv venv && uv pip install -e ".[dev]"`.

## Run one scenario

```bash
python -m market_sim run configs/baseline.yaml
```

Configuration references resolve within the selected configuration directory. Configured output directories resolve within the working directory. Pass `--out PATH` to select another destination explicitly.

That writes `out/baseline/`:

- `rounds.csv`, `day_ahead.csv`, `reserves.csv`, `metrics.csv`
- `report.md`
- `base_and_utilization.png`, `host_revenue.png`

The report repeats the numbers and is labeled simulated. Hardware floors are computed from the planning inputs in `configs/classes.yaml` (the memo's worked examples: Jetson, Seeed, RTX 5090, Ryzen, Mac mini, H100, B200, GB200 NVL72). The baseline activates three of those classes in two regions, with a thin Jetson pool that stays at its reserve.

Change the seed, horizon, δ, target utilization, day-ahead split, tip cap, or round length in the YAML. Paths are deterministic for a given file and seed.

## Sweep

```bash
python -m market_sim sweep configs/sweep.yaml
python -m market_sim sweep configs/boost_elasticity.yaml
python -m market_sim sweep configs/shock_tight.yaml
python -m market_sim sweep configs/conditional_boost.yaml
```

`configs/sweep.yaml` is one-at-a-time around the baseline: δ in {0.025, 0.05, 0.10}, target utilization, day-ahead split, tip cap on/off, round length, and thin-pool host count N. Writes `out/sweep/sweep.csv`, `report.md`, and two charts. The sweep horizon is shorter than the baseline (`horizon_days` in the sweep file).

`configs/boost_elasticity.yaml` crosses floor boost 1.0 / 1.25 / 1.5 with elasticity low / medium / high. The report includes utilization, host net / unboosted floor on sold hours and on offered hours, renter surplus, and the share of arrived demand priced out, overall and per class.

`configs/shock_tight.yaml` reruns the synthetic H100 us-east shock at δ 0.025 and 0.05 with corridor κ of 2 or 3 and λ of 1.5. It reports the peak multiple and the time to settle within 5%.

`configs/conditional_boost.yaml` runs the thin-launch book and the thick baseline at δ = 0.025, κ = 3, λ = 1.5, with constant-elasticity demand. It crosses `b_max` in {1.0, 1.3, 1.5} with elasticity low / medium / high and the bands (0.35, 0.55) and (0.45, 0.65), and adds a static 1.5 comparison. The chart is offered-hour coverage against utilization.

## Tests

```bash
python -m pytest
```

Invariants covered: no clear below the (boosted) reserve, base inside the corridor, deferred-acceptance stops by the iteration cap, real-time clearing ignores arrival order, the 25% org cap binds when other in-cap demand fills the pool, a token quote at the supplied expected utilization covers the hourly floor, and elastic acceptance is weakly decreasing in price (datacenter classes more sensitive than small boxes).

## What a run is doing

- **Floor / reserve.** Loaded kW × $/kWh × overhead, plus straight-line capex over 3 × 8760 × u. A configurable `floor_boost` (global, or overridden per class) multiplies that floor before the take gross-up: reserve = floor × boost / (1 − take). `floor_boost_mode: static` (the default) keeps that multiple fixed, so an old config still reproduces. `conditional` holds `b_max` while a trailing mean of real-time utilization is at or below `u_low`, fades linearly to 1.0 at `u_high`, and is 1.0 above that. The trailing window defaults to 24 hours (not the base-price EMA). A two-hour window followed the diurnal dip and reversed the boost, so the applied boost also eases toward the schedule (`boost_smooth`). The scenario default from the synthetic grid is `b_max` 1.3 and the band (0.35, 0.55). A pool with fewer than N hosts stays at `b_max`. With depreciation dominating the floor, boost `b` is roughly the same as depreciating at utilization `u/b`. Reserve grosses the boosted floor up for an 8% hardware-lease take (12% on the derived Full Model token floor). Host-net ratios in the report divide by the unboosted cost floor. The offered-hour ratio is the break-even metric.
- **Real-time.** Posted base per class × region, updated each round toward a utilization target, never below the boosted reserve, never above the corridor.
- **Day-ahead.** Sealed-bid uniform price per hour. Ladders move down to a fixed point, then one upgrade pass (config `day_ahead_upgrade`, default on) lets a renter bid a higher rung they can afford at the final prices. Unsold slices return to real-time. Reports show rung-loss before that pass and after it.
- **Renters.** Private max price, optional capped tip, pain thresholds, fallback ladders. A herd shares one threshold. An identical cohort is there so price dispersion can be measured. `demand_mode: elastic` draws willingness from a logistic or constant-elasticity curve (datacenter classes steeper than small boxes). `demand_mode: fixed` keeps the original price-insensitive participation. `configs/thin_launch.yaml` is the original thin fixed-demand book; `configs/baseline.yaml` is recalibrated so controller pools can reach the utilization target at boost 1.

CI reads the package version from `pyproject.toml`. It checks MAJOR.MINOR.PATCH syntax without a version ceiling.
