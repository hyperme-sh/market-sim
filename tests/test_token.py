"""Token prices cover the hourly floor at the supplied expected utilization."""

import pytest

from market_sim.floor import floor_per_hour, reserve_per_hour
from market_sim.token_pricing import implied_hourly_revenue, quote_tokens


def test_token_revenue_meets_floor_at_expected_utilization():
    floor = floor_per_hour(1.275, 0.1419, 1.3, 35625, 0, 0.50, 0)
    reserve = reserve_per_hour(floor, 0.12)
    # Throughput is an arbitrary positive parameter, not a device claim.
    prefill = 12345.0
    decode = 67.0
    u_batch = 0.5
    quote = quote_tokens(reserve, base_per_hour=0.0, prefill_tokens_per_second=prefill, decode_tokens_per_second=decode, u_batch=u_batch)
    assert quote.prefill_hourly_revenue == pytest.approx(reserve)
    assert quote.decode_hourly_revenue == pytest.approx(reserve)
    assert quote.prefill_hourly_revenue >= floor
    assert quote.decode_hourly_revenue >= floor


def test_a_higher_base_raises_the_token_price():
    floor = floor_per_hour(0.8, 0.1834, 1.05, 4500, 0, 0.5, 0)
    reserve = reserve_per_hour(floor, 0.12)
    low = quote_tokens(reserve, reserve, 1000, 1000, 0.5)
    high = quote_tokens(reserve, reserve * 3, 1000, 1000, 0.5)
    assert high.price_in_per_million > low.price_in_per_million
    assert implied_hourly_revenue(high.price_out_per_million, 1000, 0.5) == pytest.approx(reserve * 3)


def test_throughput_must_be_supplied():
    with pytest.raises(ValueError):
        quote_tokens(1.0, 1.0, 0.0, 1.0, 0.5)
