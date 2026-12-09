"""Token prices derived from the hourly reference.

The hourly reference is ``P_ref_hour = max(reserve, real-time base)``.

Throughput arguments are scenario inputs. This module does not contain a
measured tokens/s figure and will not invent one.
"""

from __future__ import annotations

from dataclasses import dataclass


def reference_hour(reserve_per_hour: float, base_per_hour: float) -> float:
    """Hourly reference used to back out a token price."""
    if reserve_per_hour < 0 or base_per_hour < 0:
        raise ValueError("prices must be non-negative")
    return max(float(reserve_per_hour), float(base_per_hour))


def price_per_million(
    reference_per_hour: float,
    tokens_per_second: float,
    u_batch: float,
) -> float:
    """USD per 1M tokens at a supplied throughput and expected batch fill.

    ``tokens_per_second`` and ``u_batch`` are caller-supplied parameters.
    """
    if tokens_per_second <= 0:
        raise ValueError("throughput parameter must be positive")
    if not 0 < u_batch <= 1:
        raise ValueError("u_batch must be in (0, 1]")
    if reference_per_hour < 0:
        raise ValueError("reference price must be non-negative")
    tokens_per_hour = 3600.0 * float(tokens_per_second) * float(u_batch)
    return float(reference_per_hour) / tokens_per_hour * 1_000_000.0


def implied_hourly_revenue(
    price_per_million_tokens: float,
    tokens_per_second: float,
    u_batch: float,
) -> float:
    """Revenue from one box-hour served at ``u_batch`` of the given throughput."""
    if tokens_per_second <= 0 or not 0 < u_batch <= 1:
        raise ValueError("throughput parameters are invalid")
    tokens = 3600.0 * float(tokens_per_second) * float(u_batch)
    return float(price_per_million_tokens) * tokens / 1_000_000.0


def loaded_hour_charge(token_charges: float, reserve_per_hour: float) -> float:
    """Minimum hourly while a certified instance stays loaded.

    Token charges count toward the hourly reserve.
    """
    if token_charges < 0 or reserve_per_hour < 0:
        raise ValueError("charges must be non-negative")
    return max(float(token_charges), float(reserve_per_hour))


@dataclass(frozen=True)
class TokenQuote:
    """A derived quote. Throughput fields are inputs, not measurements."""

    reference_per_hour: float
    prefill_tokens_per_second: float
    decode_tokens_per_second: float
    u_batch: float
    price_in_per_million: float
    price_out_per_million: float

    @property
    def prefill_hourly_revenue(self) -> float:
        return implied_hourly_revenue(
            self.price_in_per_million,
            self.prefill_tokens_per_second,
            self.u_batch,
        )

    @property
    def decode_hourly_revenue(self) -> float:
        return implied_hourly_revenue(
            self.price_out_per_million,
            self.decode_tokens_per_second,
            self.u_batch,
        )


def quote_tokens(
    reserve_per_hour: float,
    base_per_hour: float,
    prefill_tokens_per_second: float,
    decode_tokens_per_second: float,
    u_batch: float,
) -> TokenQuote:
    ref = reference_hour(reserve_per_hour, base_per_hour)
    return TokenQuote(
        reference_per_hour=ref,
        prefill_tokens_per_second=float(prefill_tokens_per_second),
        decode_tokens_per_second=float(decode_tokens_per_second),
        u_batch=float(u_batch),
        price_in_per_million=price_per_million(ref, prefill_tokens_per_second, u_batch),
        price_out_per_million=price_per_million(ref, decode_tokens_per_second, u_batch),
    )
