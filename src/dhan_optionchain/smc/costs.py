"""Transaction-cost and slippage modelling for Indian index-option trades.

This converts gross premium PnL into a realistic *net* figure by charging the
real-world frictions an option **buyer** faces on NSE/BSE:

  * Brokerage      - flat per executed order (Dhan: min(Rs 20, 0.03% of turnover)).
  * STT            - on the SELL side, as % of premium turnover.
  * Exchange txn   - % of premium turnover, both sides.
  * SEBI turnover  - % of premium turnover, both sides.
  * GST            - % on (brokerage + exchange + SEBI).
  * Stamp duty     - % of BUY-side turnover only.
  * Slippage       - models the gap between the signalled price and the real
                     fill: you buy a little higher and sell a little lower than
                     the modelled premium (configurable in bps of premium and/or
                     in ticks).

IMPORTANT: statutory rates change with budgets/circulars and differ by broker.
The defaults below reflect the post-2024 Indian options regime at the time of
writing, but they are **configurable** - verify against your contract notes and
override via ``CostModel(...)`` before trusting any net figure. This is modelling
for decision support, not tax/financial advice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class CostModel:
    """Configurable Indian F&O option cost + slippage model (buyer side)."""

    # Brokerage (per executed order)
    brokerage_flat: float = 20.0          # Rs per order
    brokerage_pct: float = 0.0003         # 0.03% of turnover
    brokerage_cap_is_min: bool = True     # charge min(flat, pct*turnover)

    # Statutory charges (as fractions of the relevant turnover)
    stt_sell_pct: float = 0.001           # 0.10% STT on SELL premium (post Oct-2024)
    exch_txn_pct: float = 0.0003503       # NSE options exchange txn (~0.03503%)
    sebi_pct: float = 0.000001            # SEBI turnover fee (Rs 10 / crore)
    gst_pct: float = 0.18                 # 18% GST on (brokerage+exch+sebi)
    stamp_buy_pct: float = 0.00003        # 0.003% stamp duty on BUY turnover

    # Slippage
    slippage_bps: float = 5.0             # bps of premium applied per fill side
    slippage_ticks: float = 0.0           # extra fixed ticks of slippage per side
    tick_size: float = 0.05

    def slip(self, premium: float, side: str) -> float:
        """Return the realistic fill premium after slippage.

        Buys fill higher, sells fill lower (you cross the spread/impact).
        """
        adj = premium * (self.slippage_bps / 10_000.0) + self.slippage_ticks * self.tick_size
        if side == "buy":
            return premium + adj
        return max(premium - adj, 0.0)

    def order_brokerage(self, turnover: float) -> float:
        if turnover <= 0:
            return 0.0
        if self.brokerage_cap_is_min:
            return min(self.brokerage_flat, self.brokerage_pct * turnover)
        return self.brokerage_flat

    def round_trip(self, legs: List[Tuple[str, float, float]]) -> dict:
        """Compute total charges for a set of legs.

        `legs` is a list of (side, premium, quantity) where side is 'buy'/'sell',
        premium is the *fill* premium (post-slippage) and quantity is contracts.
        Returns a breakdown dict including 'total'.
        """
        brokerage = stt = exch = sebi = stamp = 0.0
        buy_turnover = sell_turnover = 0.0
        for side, premium, qty in legs:
            turnover = premium * qty
            if turnover <= 0:
                continue
            brokerage += self.order_brokerage(turnover)
            exch += self.exch_txn_pct * turnover
            sebi += self.sebi_pct * turnover
            if side == "buy":
                buy_turnover += turnover
                stamp += self.stamp_buy_pct * turnover
            else:
                sell_turnover += turnover
                stt += self.stt_sell_pct * turnover
        gst = self.gst_pct * (brokerage + exch + sebi)
        total = brokerage + stt + exch + sebi + gst + stamp
        return {
            "brokerage": round(brokerage, 2),
            "stt": round(stt, 2),
            "exchange": round(exch, 2),
            "sebi": round(sebi, 4),
            "gst": round(gst, 2),
            "stamp": round(stamp, 2),
            "total": round(total, 2),
            "buy_turnover": round(buy_turnover, 2),
            "sell_turnover": round(sell_turnover, 2),
        }


# A heavier preset for stress-testing an edge under pessimistic friction.
CONSERVATIVE = CostModel(slippage_bps=15.0, slippage_ticks=1.0)
