"""Portfolio aggregation and scenario P&L."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from bond import Bond, KRD_BUCKETS
from curve import YieldCurve


@dataclass
class Position:
    bond: Bond
    notional: float  # face amount (price is per 100 face)

    def market_value(self, curve: YieldCurve) -> float:
        return self.bond.price(curve) * self.notional / 100.0

    def dv01(self, curve: YieldCurve) -> float:
        return self.bond.dv01(curve) * self.notional / 100.0


@dataclass
class Portfolio:
    name: str
    positions: list[Position] = field(default_factory=list)

    def add(self, bond: Bond, notional: float):
        self.positions.append(Position(bond, notional))
        return self

    def market_value(self, curve: YieldCurve) -> float:
        return sum(p.market_value(curve) for p in self.positions)

    def dv01(self, curve: YieldCurve) -> float:
        return sum(p.dv01(curve) for p in self.positions)

    def effective_duration(self, curve: YieldCurve) -> float:
        """MV-weighted effective duration."""
        mv = self.market_value(curve)
        if mv == 0:
            return 0.0
        return sum(p.market_value(curve) * p.bond.effective_duration(curve)
                   for p in self.positions) / mv

    def effective_convexity(self, curve: YieldCurve) -> float:
        mv = self.market_value(curve)
        if mv == 0:
            return 0.0
        return sum(p.market_value(curve) * p.bond.effective_convexity(curve)
                   for p in self.positions) / mv

    def key_rate_durations(self, curve: YieldCurve, buckets=None):
        if buckets is None:
            buckets = KRD_BUCKETS
        mv = self.market_value(curve)
        agg = {float(b): 0.0 for b in buckets}
        for p in self.positions:
            w = p.market_value(curve) / mv if mv else 0
            for k, v in p.bond.key_rate_durations(curve, buckets).items():
                agg[k] += w * v
        return agg

    def scenario_pnl(self, base: YieldCurve, scenarios: dict[str, YieldCurve]):
        """Returns dict {scenario_name: P&L in dollars, % return}."""
        mv0 = self.market_value(base)
        out = {}
        for name, shocked in scenarios.items():
            mv1 = self.market_value(shocked)
            pnl = mv1 - mv0
            out[name] = {"pnl": pnl, "return_pct": pnl / mv0 * 100 if mv0 else 0.0}
        return out


# ---- Presets ----

def bullet(notional_total: float = 10_000_000) -> Portfolio:
    """Single 10y bond, all eggs in one basket."""
    p = Portfolio("Bullet (10y)")
    p.add(Bond(coupon=0.0430, maturity=10), notional_total)
    return p


def barbell(notional_total: float = 10_000_000) -> Portfolio:
    """50/50 split between 2y and 30y. Same duration as 10y bullet at fair value
    but more convexity."""
    p = Portfolio("Barbell (2y/30y)")
    # weights chosen to roughly match a 10y bullet's duration: ~7.5y each side
    # 2y gets larger notional, 30y smaller
    p.add(Bond(coupon=0.0400, maturity=2), notional_total * 0.70)
    p.add(Bond(coupon=0.0455, maturity=30), notional_total * 0.30)
    return p


def ladder(notional_total: float = 10_000_000) -> Portfolio:
    """Equal notional in 2/3/5/7/10/20/30y."""
    p = Portfolio("Ladder (2-30y)")
    rungs = [(2, 0.0400), (3, 0.0400), (5, 0.0405),
             (7, 0.0415), (10, 0.0430), (20, 0.0460), (30, 0.0455)]
    per = notional_total / len(rungs)
    for mat, cpn in rungs:
        p.add(Bond(coupon=cpn, maturity=mat), per)
    return p
