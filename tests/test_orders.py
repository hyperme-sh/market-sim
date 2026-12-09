"""Pain thresholds change the ladder clearing sees. Notify does not."""

from market_sim.orders import Order, PainState, Rung, apply_pain


def _order(notify=None, confirm=None, auto_fallback=None, stop=None, second=True):
    rungs = [
        Rung("H", max_price=1.5, willingness=1.5, notify=notify, confirm=confirm, auto_fallback=auto_fallback, stop=stop),
    ]
    if second:
        rungs.append(Rung("L", max_price=0.6, willingness=0.6))
    return Order("a", "org", tuple(rungs), quantity=1, tip=0, lottery=1)


def test_notify_does_not_change_the_effective_max():
    state = PainState()
    order = _order(notify=0.4)
    seen = apply_pain(order, {"H": 0.5, "L": 0.2}, state, hysteresis=0.05)
    assert seen is not None
    assert seen.rungs[0].max_price == 1.5
    assert seen.rungs[0].pool_id == "H"
    assert state.notify_count == 1


def test_unconfirmed_confirm_lowers_the_effective_max():
    state = PainState(confirmed=False)
    order = _order(confirm=0.8)
    seen = apply_pain(order, {"H": 0.9, "L": 0.2}, state)
    assert seen.rungs[0].max_price == 0.8
    state.confirmed = True
    seen = apply_pain(order, {"H": 0.9, "L": 0.2}, state)
    assert seen.rungs[0].max_price == 1.5


def test_auto_fallback_skips_until_hysteresis_releases():
    state = PainState()
    order = _order(auto_fallback=1.0)
    seen = apply_pain(order, {"H": 1.05, "L": 0.2}, state, hysteresis=0.05)
    assert [rung.pool_id for rung in seen.rungs] == ["L"]
    assert state.fallen_back[0] is True
    # Still above threshold × (1 − 0.05) = 0.95, so the rung stays skipped.
    seen = apply_pain(order, {"H": 0.96, "L": 0.2}, state, hysteresis=0.05)
    assert [rung.pool_id for rung in seen.rungs] == ["L"]
    seen = apply_pain(order, {"H": 0.95, "L": 0.2}, state, hysteresis=0.05)
    assert seen.rungs[0].pool_id == "H"


def test_stop_drops_the_ladder():
    state = PainState()
    order = _order(stop=1.0)
    assert apply_pain(order, {"H": 1.0, "L": 0.2}, state) is None
