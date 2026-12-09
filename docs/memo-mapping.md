# Model assumptions

Scenario files specify hardware and token take rates. Token charges count toward the hourly minimum while an instance is loaded.

The package is a research simulator. Scenario YAML is synthetic. Nothing it prints is a measured Fyber number, and it has no built-in tokens/s.

| Module | What it implements |
|---|---|
| `market_sim/floor.py` | Energy + 3-year depreciation, network `u` clamped to 30–70%, reserve = floor × floor_boost / (1 − take). `floor_boost` may be static or a function of trailing utilization. Stripe checkout gross-up is a separate helper; clearing prices are the pre-Stripe USD price. |
| `market_sim/controller.py` | Asymmetric utilization error, base update, corridor cap, thin-pool pin at reserve. |
| `market_sim/orders.py` | Private max, capped tip, four pain levels. Notify does not enter clearing. |
| `market_sim/demand.py` | Fixed demand, or logistic / constant-elasticity willingness. Datacenter classes are more price-sensitive. |
| `market_sim/clearing.py` | Real-time deferred acceptance. Day-ahead sealed-bid uniform price, downward-only, then an optional one-pass upgrade (on by default). Share cap, tip cap, lottery, batch close. |
| `market_sim/token_pricing.py` | `P_ref = max(reserve, base)` with the 12% Full Model reserve. Prefill and decode are separate. Throughput is an argument. |
| `market_sim/scenario.py` | Class catalog, host entry/exit, renter herds, whales, identical cohort, diurnal factor, shock. |
| `market_sim/simulate.py` | 15-minute (configurable) rounds, day-ahead hourly blocks, network-assigned slices, prepaid orders. |
| `market_sim/metrics.py` | Volatility, utilization, cascades, rung-loss, fairness, host revenue vs floor, surplus, shock settle. |
| `market_sim/sweep.py` | One-at-a-time grid over δ, U*, day-ahead split, tip cap, round length, N. Crossed grids for floor boost × elasticity and for the tighter-cap shock. |

## Interpretations

These are choices the memos leave open. The code follows the reading below.

1. **Share cap is a priority band, not a hard ban.** Over-cap quantity ranks after every in-cap unit. When other orgs' in-cap demand fills the pool, the cap binds. When it does not, over-cap quantity can still take leftover supply. Cap size is `share_cap × supply` (so 25% of 8 slots is 2). A cap below one slot is allowed to be fractional; the sim allocates fractional slots so a 15-minute round and a 25% cap are both defined.

2. **Thin pools batch-clear at reserve.** The bid memo also says real-time is first-come in a thin pool. A literal queue would make the result depend on arrival inside the round, which contradicts the fairness rule and the deferred-acceptance fixed point. This sim pins the base at reserve and still clears the batch. "First come" is read as posted-price take-it-or-leave-it.

3. **Day-ahead price when the share cap binds.** Uniform price is `max(reserve, highest rejected in-cap bid)`. Over-cap rejections do not set the price. Over-cap units fill leftover supply only if their bid is at least that price, so a winner never pays above their bid. Ranking in-cap ahead of a higher over-cap bid is the bid memo's rule; letting that higher rejected bid set the price would charge some winners more than they offered.

4. **Pain uses a lagged EMA.** Thresholds are checked against the EMA entering the round, not against the base just posted. The EMA is then updated with that posted base. Hysteresis is multiplicative: a fallen-back rung returns only when `ema <= threshold × (1 − hysteresis)`. Suggested defaults in the generator are fractions of the renter's own max (notify 60%, confirm 80%, auto-fallback near 92%, stop at max) plus per-renter jitter, except the herd, which shares one threshold. Confirm lowers the effective max until `confirmed` is set. Stop deletes the rest of the ladder. Synthetic agents do not reply mid-run, so an unconfirmed confirm stays in force.

5. **"No demand, the base sits at reserve"** is the steady state of the multiplicative update (a full down-step each empty round), not an instant reset. Thin pools are the instant pin.

6. **Utilization hits 1 when demand ≥ supply, but a round is scarce for tips only when demand > supply.** Exact fill pays the base and still takes a full up-step. That matches the two sentences in §1 and §2, which are not the same condition.

7. **Rounds are independent host-slots.** One slot is one host for the round. The price is USD per box-hour; a slot's box-hours are `round_minutes / 60`. Multi-hour all-or-nothing bids are not modeled on either layer. The floor memo's contiguous runs and the bid memo's "must-have-all, day-ahead only" do not specify a bundle algorithm; v1 leaves bundles out.

8. **Unsold day-ahead slots are added to real-time supply that hour**, split across the hour's rounds as extra slots (the memo: real-time is at least its share, plus unsold day-ahead). The network assigns the split; hosts do not.

9. **Empty day-ahead blocks** are not a traded price, so they are not pushed into the 7-day median. For the rung-loss counterfactual only, an empty block with supply is treated as clearing at reserve (a lone bidder would pay reserve).

10. **One controller per class × region.** Tier is a tie-break after tip (gold > silver > bronze > any), not a separate pool or a separate controller. The bid memo's open question 9 is unresolved; this is the smaller reading. Hosts inside a class share the class reference floor. Bronze's separate band and reliability weight are not simulated.

11. **Fee placement is the gross-up** written in the floor formula (`floor / (1 − take)`), not `floor × 1.08`. That is open question 14. Take comes off the renter's payment, including a tip, before host net is compared with the floor.

12. **Public fallback** is an optional last rung with unlimited supply at a configured spread. It pays no host. The spread is a scenario input.

13. **No per-hour ±25% speed limit.** The memo offers that as an alternative to a smaller δ. Only the per-round δ is implemented.

14. **Day-ahead share is not clamped** to keep real-time at or above 15%. The report flags a split that violates it. Baseline uses 75% / 25%.

15. **Rung-loss vs final-price-optimal** compares the rung won with the best rung whose final uniform price is inside the renter's willingness. The comparison does not, by itself, re-clear. `market.day_ahead_upgrade` (default on) then runs one re-clear and commits it: stayers bid the rung they hold, and a renter who can afford a higher rung bids that rung instead. Reports show the price-taker gap before that pass and after it. The bid memo called the pass optional; this flag is the reading that makes it the rule. Turn the flag off to keep the downward-only book.

16. **Token throughput is required input.** `quote_tokens` rejects a non-positive rate. Config values named `synthetic_*_tokens_per_s` are not measurements. The loaded-hour minimum is `max(token charges, reserve)`. The reserve here is the boosted Full Model reserve when `floor_boost` is set.

17. **Prepaid real-time orders** are the only orders the sim generates. It does not model cancel-after-close or fake demand. The bid memo's prefund rule is why.

18. **Demand quantities are calibrated** so expected load is near `rt_target_load` / `da_target_load`. That is a scenario knob so the controller is observable. It is not in the memos. `load_basis: rt_slice` aims at the nominal real-time host count (the original generator). `expected_rt` adds `da_unsold_residual ×` day-ahead hosts, because unsold day-ahead is offered again in real time. `offered` aims at every host. Elastic mode divides the target by the share of willingness draws that can pay the unboosted reserve, so the target is an effective load at that reserve.

19. **Lottery ties** break toward the lower lottery number. A duplicated lottery falls through to `order_id`, which is not submission order.

20. **Floor boost.** `market.floor_boost` (default 1) multiplies the cost floor before the take gross-up: `reserve = floor × boost / (1 − take)`. A class catalog field `floor_boost` overrides the global value. `market.floor_boost_by_class` overrides the catalog, so a sweep can move one class. The unboosted floor stays the cost used in host-net ratios. The offered-hour ratio (host net per offered box-hour, divided by that cost floor) is the break-even metric under sparse utilization. Depreciation per hour is proportional to `1/u` and dominates the memo floors, so boost `b` is roughly the same change as depreciating at utilization `u/b`. Energy and host margin do not scale, so the match is approximate. The 30–70% clamp on `u` is unchanged; boost is how a scenario carries a thicker static margin without unclamping `u`.

21. **Elastic renter demand.** `renters.demand_mode: elastic` draws a dollar willingness from a logistic curve or a constant-elasticity (Pareto) tail. Named levels are `low`, `medium`, and `high`. Datacenter and liquid-cooled classes use a steeper curve than home and workstation classes at the same level. Willingness is anchored to the reserve at boost 1, not to the boosted reserve, so raising the boost prices renters out. The recalibrated baseline uses the constant-elasticity curve at `medium`. `demand_mode: fixed` is the original generator: max prices are multiples of the posted reserve and participation does not depend on the price level (pain thresholds still do). Share of demand priced out is arrived real-time quantity whose preferred-class max is below the posted base, divided by arrived quantity.

22. **Thin launch vs recalibrated baseline.** The first baseline's controller pools sat near 0.49 utilization. Demand was sized to the nominal real-time slice while unsold day-ahead spilled back into real-time supply, and the willingness mass above the reserve was thin, so the controller could not climb to U* = 0.70. `configs/baseline.yaml` now sizes effective load at the unboosted reserve above that target (including a residual of unsold day-ahead) and uses elastic demand, so a boost of 1.0 has enough demand for the controller to reach the target. `configs/thin_launch.yaml` keeps the original fixed, thin book.

23. **Tighter shock corridor.** The shock grid (`configs/shock_tight.yaml`) is a scenario, not a change to the memo's suggested starting cap (κ = 4, λ = 2). It reruns the synthetic H100 us-east shock at δ of 0.025 and 0.05 with κ of 2 or 3 and λ of 1.5. Peak multiple and time-to-settle are reported for that shocked pool. Peak multiple is peak base over the pre-shock mean. Settle time is hours after the shock until the base stays within 5% of the later-path median. The baseline and thin-launch scenarios now use that tighter corridor as their controller: δ = 0.025, κ = 3, λ = 1.5.

24. **Conditional floor boost.** `market.floor_boost_mode` is `static` or `conditional`. Static mode, which is what you get when the key is absent, multiplies the floor by `floor_boost` on every round. That is also what `conditional_floor_boost` returns when both `u_low` and `u_high` are infinite, so an old config reproduces. Conditional mode sets the reserve from a trailing mean of real-time utilization over `boost_window_hours` (default 24). `boost_window_rounds` overrides that with a round count. There is no smoothed-utilization series on the controller; the base-price EMA is a different number and is not used here. A two-hour window followed the diurnal dip and reversed the boost, so the default is a full day. The window is read before the round and appended after the clear, so the reserve lags the market. Day-ahead takes one step of that reserve for the whole day; it does not smooth once per hour. A cold start fills the window with zeros, so the boost opens at `b_max`. The schedule is `b_max` at or below `u_low`, 1.0 at or above `u_high`, and linear in between. A pool with fewer than N hosts uses `b_max` when `boost_on_thin_supply` is on. `boost_hysteresis` (default 0.03) shifts both thresholds in the direction the trailing mean has been moving, and the direction flips only after the mean moves by half that gap. `boost_smooth` (default 0.25 on the scenario files, 1.0 if the key is omitted) walks the applied boost toward the schedule once per real-time round. Per-class overrides follow the same order as the static boost: global, then the class catalog (`boost_u_low`, `boost_u_high`), then `market.*_by_class`. Host entry and exit still compare revenue per offered hour with the unboosted floor. The scenario default, from the synthetic grid in `configs/conditional_boost.yaml`, is `b_max` 1.3 with the band (0.35, 0.55).
