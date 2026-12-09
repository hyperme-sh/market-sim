"""Real-time deferred acceptance, day-ahead uniform price, fairness."""

import pytest

from market_sim.clearing import PoolView, allocation_key, clear_day_ahead, clear_realtime, org_quantity
from market_sim.metrics import commit_upgrade_pass, price_taker_rung_loss, upgrade_pass_gains
from market_sim.orders import Order, Rung, capped_tip


def _rung(pool, price):
    return Rung(pool, max_price=price, willingness=price)


def _order(oid, org, rungs, tip=0.0, lottery=0, qty=1.0, tier=0):
    return Order(oid, org, tuple(rungs), quantity=qty, tip=tip, tier_rank=tier, lottery=lottery)


def _pools(**specs):
    return {
        pid: PoolView(pid, supply=supply, base=base, reserve=reserve)
        for pid, (supply, base, reserve) in specs.items()
    }


def test_illustrative_realtime_round():
    # pricing-bid-process §7, made-up numbers. Lottery order among the
    # zero-tip H bids is F, then A, then B, matching the memo's "say".
    orders = [
        _order("A", "A", [_rung("H", 1.50)], lottery=2),
        _order("B", "B", [_rung("H", 1.20), _rung("L", 0.60)], lottery=3),
        _order("C", "C", [_rung("H", 1.10), _rung("L", 0.50)], tip=0.05, lottery=11),
        _order("D", "D", [_rung("H", 0.90), _rung("L", 0.50)], lottery=4),
        _order("E", "E", [_rung("H", 1.30)], tip=0.10, lottery=10),
        _order("F", "F", [_rung("H", 1.05), _rung("L", 0.45)], lottery=1),
        _order("G", "G", [_rung("L", 0.70)], lottery=5),
        _order("J", "J", [_rung("L", 0.42)], lottery=6),
    ]
    pools = _pools(H=(4, 1.00, 0.01), L=(6, 0.40, 0.01))
    result = clear_realtime(orders, pools, share_cap=0.25, tip_cap=0.10)
    assert result.hit_iteration_cap is False
    assert result.passes <= 50
    assert result.pools["H"].demand == pytest.approx(5)
    assert result.pools["L"].demand == pytest.approx(4)
    assert result.pools["H"].scarce is True
    assert result.pools["L"].scarce is False
    pays = {fill.order_id: (fill.pool_id, fill.pay_per_hour) for fill in result.fills}
    assert pays["E"] == ("H", pytest.approx(1.10))
    assert pays["C"] == ("H", pytest.approx(1.05))
    assert pays["A"][0] == "H" and pays["A"][1] == pytest.approx(1.00)
    assert pays["F"][0] == "H" and pays["F"][1] == pytest.approx(1.00)
    assert "B" not in {fill.order_id for fill in result.fills if fill.pool_id == "H"}
    for oid in ("B", "D", "G", "J"):
        assert pays[oid][0] == "L"
        assert pays[oid][1] == pytest.approx(0.40)


def test_realtime_clearing_ignores_arrival_order():
    orders = [
        _order("A", "A", [_rung("H", 1.50)], lottery=2),
        _order("B", "B", [_rung("H", 1.20), _rung("L", 0.60)], lottery=3),
        _order("C", "C", [_rung("H", 1.10), _rung("L", 0.50)], tip=0.05, lottery=11),
        _order("E", "E", [_rung("H", 1.30)], tip=0.10, lottery=10),
        _order("F", "F", [_rung("H", 1.05), _rung("L", 0.45)], lottery=1),
    ]
    pools = _pools(H=(2, 1.00, 0.01), L=(3, 0.40, 0.01))
    # No share cap here: the point is arrival order and tip rank. A 25% cap on
    # two slots would split each bid and is covered by the share-cap test.
    forward = clear_realtime(orders, pools, share_cap=None, tip_cap=0.10)
    backward = clear_realtime(list(reversed(orders)), pools, share_cap=None, tip_cap=0.10)
    rotated = clear_realtime(orders[2:] + orders[:2], pools, share_cap=None, tip_cap=0.10)
    assert allocation_key(forward) == allocation_key(backward) == allocation_key(rotated)
    # Higher tip beats an earlier arrival.
    h_fills = [fill for fill in forward.fills if fill.pool_id == "H"]
    assert {fill.order_id for fill in h_fills} == {"E", "C"}


def test_share_cap_binds_when_others_can_fill_the_pool():
    orders = [
        _order("A", "whale", [_rung("H", 5.0)], tip=1.0, lottery=1, qty=8),
        _order("B", "b", [_rung("H", 5.0)], tip=0.0, lottery=2, qty=2),
        _order("C", "c", [_rung("H", 5.0)], tip=0.0, lottery=3, qty=2),
        _order("D", "d", [_rung("H", 5.0)], tip=0.0, lottery=4, qty=2),
        _order("E", "e", [_rung("H", 5.0)], tip=0.0, lottery=5, qty=2),
    ]
    pools = _pools(H=(8, 1.0, 0.5))
    result = clear_realtime(orders, pools, share_cap=0.25, tip_cap=None)
    shares = org_quantity(result, "H")
    assert shares["whale"] == pytest.approx(2.0)
    assert sum(shares.values()) == pytest.approx(8.0)
    assert result.pools["H"].scarce is True


def test_never_clears_below_reserve_or_above_max():
    orders = [
        _order("low", "low", [_rung("H", 0.5)], lottery=1),
        _order("ok", "ok", [_rung("H", 3.0)], tip=5.0, lottery=2),
        _order("other", "other", [_rung("H", 3.0)], tip=0.0, lottery=3),
    ]
    pools = _pools(H=(1, 1.0, 1.0))
    result = clear_realtime(orders, pools, share_cap=None, tip_cap=0.10)
    assert [fill.order_id for fill in result.fills] == ["ok"]
    pay = result.fills[0].pay_per_hour
    assert pay >= 1.0 - 1e-12
    assert pay <= 3.0 + 1e-12
    # Two willing bids, one slot: scarce. Tip is capped at 10% of base.
    assert result.pools["H"].scarce is True
    assert pay == pytest.approx(1.10)
    assert capped_tip(5.0, 1.0, 0.10) == pytest.approx(0.10)


def test_day_ahead_uniform_price_and_downward_only_gap():
    orders = [
        _order("A", "A", [_rung("H", 5.0), _rung("L", 5.0)], lottery=1),
        _order("B", "B", [_rung("H", 6.0)], lottery=2),
        _order("C", "C", [_rung("H", 4.0)], lottery=3),
    ]
    pools = _pools(H=(1, 1.0, 1.0), L=(5, 1.0, 1.0))
    result = clear_day_ahead(orders, pools, share_cap=None)
    assert result.hit_iteration_cap is False
    assert result.passes <= 50
    won = {fill.order_id: fill.pool_id for fill in result.fills}
    assert won["B"] == "H"
    assert won["A"] == "L"
    assert "C" not in won
    # After A leaves, H has one bidder and the uniform price falls to reserve.
    assert result.final_price["H"] == pytest.approx(1.0)
    assert result.fills[[f.order_id for f in result.fills].index("B")].pay_per_hour >= 1.0
    loss = price_taker_rung_loss(orders, result)
    assert loss["downshifts"] >= 1
    # One upgrade pass does not hand H to A: B still outbids A.
    assert upgrade_pass_gains(orders, result, pools, share_cap=None) == 0


def test_upgrade_pass_seats_a_renter_when_the_stayer_leaves():
    # Downward only leaves U on L. H's final price is the reserve, which U
    # can pay, but U cannot climb back. On the upgrade pass the renter who
    # was holding H bids X instead, and U takes the seat they left.
    orders = [
        _order("Big", "Big", [_rung("X", 9.0)], lottery=1),
        _order("S", "S", [_rung("X", 5.0), _rung("H", 5.0)], lottery=2),
        _order("U", "U", [_rung("H", 4.0), _rung("L", 4.0)], lottery=3),
        _order("Other", "Other", [_rung("L", 2.0)], lottery=4),
    ]
    pools = _pools(X=(1, 1.0, 1.0), H=(1, 1.0, 1.0), L=(1, 1.0, 1.0))
    downward = clear_day_ahead(orders, pools, share_cap=None)
    won = {fill.order_id: fill.pool_id for fill in downward.fills}
    assert won["U"] == "L"
    assert won["S"] == "H"
    before = price_taker_rung_loss(orders, downward)
    upgraded, gains = commit_upgrade_pass(orders, downward, pools, share_cap=None)
    assert gains >= 1
    upgraded_won = {fill.order_id: fill.pool_id for fill in upgraded.fills}
    assert upgraded_won["U"] == "H"
    assert all(fill.pay_per_hour + 1e-9 >= 1.0 for fill in upgraded.fills)
    after = price_taker_rung_loss(orders, upgraded)
    assert after["gaps"] < before["gaps"]


def test_day_ahead_share_cap_does_not_set_price_from_over_cap_bids():
    # Supply 4, 25% cap → 1 in-cap unit per org. A's extra units must not
    # pull the uniform price above the in-cap losers, and B must not pay
    # more than B bid.
    orders = [
        _order("A", "A", [_rung("H", 10.0)], lottery=1, qty=4),
        _order("B", "B", [_rung("H", 3.0)], lottery=2, qty=1),
    ]
    pools = _pools(H=(4, 1.0, 1.0))
    result = clear_day_ahead(orders, pools, share_cap=0.25)
    pays = {fill.order_id: fill.pay_per_hour for fill in result.fills}
    assert pays["B"] <= 3.0 + 1e-9
    assert all(pay >= 1.0 - 1e-9 for pay in pays.values())
    assert org_quantity(result, "H")["A"] <= 4


def test_fixed_point_guard_stops_at_max_passes():
    orders = []
    pools = {}
    rungs = []
    for index in range(55):
        pid = f"p{index}"
        pools[pid] = PoolView(pid, supply=1, base=1.0, reserve=0.1)
        rungs.append(_rung(pid, 2.0))
        orders.append(_order(f"block{index}", f"block{index}", [_rung(pid, 2.0)], tip=1.0, lottery=index))
    traveler = _order("traveler", "traveler", rungs, tip=0.0, lottery=10_000)
    result = clear_realtime(orders + [traveler], pools, share_cap=None, tip_cap=None, max_passes=50)
    assert result.hit_iteration_cap is True
    assert result.passes == 50


def test_tips_off_means_scarce_rounds_pay_the_base():
    orders = [
        _order("A", "A", [_rung("H", 5)], tip=1.0, lottery=1),
        _order("B", "B", [_rung("H", 5)], tip=0.2, lottery=2),
    ]
    pools = _pools(H=(1, 1.0, 0.5))
    result = clear_realtime(orders, pools, share_cap=None, tip_cap=0.0)
    assert result.fills[0].pay_per_hour == pytest.approx(1.0)
    assert result.pools["H"].scarce is True
