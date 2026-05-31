"""Synthetic option-chain generator.

Produces a Dhan-shaped payload (same schema as ``/optionchain`` ``data``) using a
Black-Scholes model so the whole pipeline can run end-to-end with no Dhan
credentials. Useful for demos, tests and offline development.
"""

from __future__ import annotations

import math
import random
from datetime import date, datetime
from typing import Optional

SQRT_2PI = math.sqrt(2.0 * math.pi)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / SQRT_2PI


def _bs_greeks(S: float, K: float, T: float, r: float, sigma: float, is_call: bool) -> dict:
    """Black-Scholes price + greeks. T in years, sigma annualised vol."""
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        intrinsic = max(S - K, 0.0) if is_call else max(K - S, 0.0)
        return {"price": intrinsic, "delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    disc = math.exp(-r * T)
    if is_call:
        price = S * _norm_cdf(d1) - K * disc * _norm_cdf(d2)
        delta = _norm_cdf(d1)
        theta = (-(S * _norm_pdf(d1) * sigma) / (2 * math.sqrt(T))
                 - r * K * disc * _norm_cdf(d2))
    else:
        price = K * disc * _norm_cdf(-d2) - S * _norm_cdf(-d1)
        delta = _norm_cdf(d1) - 1.0
        theta = (-(S * _norm_pdf(d1) * sigma) / (2 * math.sqrt(T))
                 + r * K * disc * _norm_cdf(-d2))
    gamma = _norm_pdf(d1) / (S * sigma * math.sqrt(T))
    vega = S * _norm_pdf(d1) * math.sqrt(T)
    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "theta": theta / 365.0,      # per-day
        "vega": vega / 100.0,        # per 1% vol
    }


def generate_mock_chain(
    spot: float = 25650.0,
    strike_step: float = 50.0,
    n_strikes_each_side: int = 20,
    base_iv: float = 0.12,
    days_to_expiry: float = 7.0,
    seed: Optional[int] = 42,
) -> dict:
    """Return a synthetic payload matching the Dhan /optionchain `data` schema."""
    rng = random.Random(seed)
    r = 0.065
    T = max(days_to_expiry, 0.5) / 365.0
    atm = round(spot / strike_step) * strike_step

    oc: dict = {}
    for i in range(-n_strikes_each_side, n_strikes_each_side + 1):
        strike = atm + i * strike_step
        if strike <= 0:
            continue
        # Simple volatility smile: IV rises as we move away from ATM.
        smile = base_iv + 0.0015 * abs(i) + rng.uniform(-0.003, 0.003)
        ce = _bs_greeks(spot, strike, T, r, smile, is_call=True)
        pe = _bs_greeks(spot, strike, T, r, smile, is_call=False)
        # Liquidity concentrates near ATM.
        liq = math.exp(-((i / 6.0) ** 2))
        oc[f"{strike:.6f}"] = {
            "ce": _side(ce, smile, liq, rng),
            "pe": _side(pe, smile, liq, rng),
        }
    return {"last_price": round(spot, 2), "oc": oc}


def _side(g: dict, iv: float, liq: float, rng: random.Random) -> dict:
    price = max(round(g["price"], 2), 0.05)
    # Spread widens for illiquid (far) strikes.
    tick = 0.05
    half_spread = max(tick, round(price * (0.002 + 0.02 * (1 - liq)), 2))
    bid = max(round(price - half_spread, 2), 0.05)
    ask = round(price + half_spread, 2)
    oi = int(max(0, 4_000_000 * liq * rng.uniform(0.6, 1.4)))
    prev_oi = int(oi * rng.uniform(0.7, 1.1))
    vol = int(max(0, 120_000_000 * liq * rng.uniform(0.4, 1.6)))
    return {
        "average_price": round(price * rng.uniform(0.95, 1.05), 2),
        "greeks": {
            "delta": round(g["delta"], 5),
            "theta": round(g["theta"], 5),
            "gamma": round(g["gamma"], 5),
            "vega": round(g["vega"], 5),
        },
        "implied_volatility": round(iv * 100, 6),
        "last_price": price,
        "oi": oi,
        "previous_close_price": round(price * rng.uniform(0.8, 1.3), 2),
        "previous_oi": prev_oi,
        "previous_volume": int(vol * rng.uniform(0.7, 1.1)),
        "security_id": rng.randint(40000, 90000),
        "top_ask_price": ask,
        "top_ask_quantity": int(max(75, 2000 * liq * rng.uniform(0.5, 1.5))),
        "top_bid_price": bid,
        "top_bid_quantity": int(max(75, 2000 * liq * rng.uniform(0.5, 1.5))),
        "volume": vol,
    }
